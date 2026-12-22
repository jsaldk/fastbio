use std::fmt::Write as FmtWrite;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;

use flate2::write::{DeflateEncoder, ZlibEncoder};
use flate2::Compression;

use crate::math::{fmt_java_f32, fmt_java_f64};
use crate::stats::{FinalReport, ModuleStatus};

pub fn render_fastqc_data(r: &FinalReport) -> String {
    let mut out = String::with_capacity(32 * 1024);
    out.push_str("##FastQC\t0.11.2\n");

    // 1. Basic Statistics
    out.push_str(">>Basic Statistics\tpass\n");
    out.push_str("#Measure\tValue\n");
    let _ = writeln!(out, "Filename\t{}", r.filename);
    let _ = writeln!(out, "File type\t{}", r.file_type);
    let _ = writeln!(out, "Encoding\t{}", r.encoding.name);
    let _ = writeln!(out, "Total Sequences\t{}", r.total_sequences);
    let _ = writeln!(
        out,
        "Sequences flagged as poor quality\t{}",
        r.filtered_sequences
    );
    let _ = writeln!(out, "Sequence length\t{}", r.seq_len_str);
    let _ = writeln!(out, "%GC\t{}", r.pct_gc);
    out.push_str(">>END_MODULE\n");

    // 2. Per base sequence quality
    if let Some((st, ref rows)) = r.per_base_quality {
        let _ = writeln!(out, ">>Per base sequence quality\t{}", st.lower());
        out.push_str("#Base\tMean\tMedian\tLower Quartile\tUpper Quartile\t10th Percentile\t90th Percentile\n");
        for row in rows {
            let _ = writeln!(
                out,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}",
                row.label,
                fmt_java_f64(row.mean),
                fmt_java_f64(row.median),
                fmt_java_f64(row.lower_q),
                fmt_java_f64(row.upper_q),
                fmt_java_f64(row.p10),
                fmt_java_f64(row.p90)
            );
        }
        out.push_str(">>END_MODULE\n");
    }

    // 3. Per tile sequence quality
    if let Some(ref tile) = r.per_tile_quality {
        let _ = writeln!(out, ">>Per tile sequence quality\t{}", tile.status.lower());
        out.push_str("#Tile\tBase\tMean\n");
        for (ti, &tile_id) in tile.tiles.iter().enumerate() {
            for (gi, lbl) in tile.labels.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "{}\t{}\t{}",
                    tile_id,
                    lbl,
                    fmt_java_f64(tile.means[ti][gi])
                );
            }
        }
        out.push_str(">>END_MODULE\n");
    }

    // 4. Per sequence quality scores
    if let Some(ref psq) = r.per_seq_quality {
        let _ = writeln!(out, ">>Per sequence quality scores\t{}", psq.status.lower());
        out.push_str("#Quality\tCount\n");
        for &(q, cnt) in &psq.rows {
            let _ = writeln!(out, "{}\t{}", q, fmt_java_f64(cnt));
        }
        out.push_str(">>END_MODULE\n");
    }

    // 5. Per base sequence content
    if let Some((st, ref rows)) = r.per_base_content {
        let _ = writeln!(out, ">>Per base sequence content\t{}", st.lower());
        out.push_str("#Base\tG\tA\tT\tC\n");
        for row in rows {
            let _ = writeln!(
                out,
                "{}\t{}\t{}\t{}\t{}",
                row.label,
                fmt_java_f64(row.g),
                fmt_java_f64(row.a),
                fmt_java_f64(row.t),
                fmt_java_f64(row.c)
            );
        }
        out.push_str(">>END_MODULE\n");
    }

    // 6. Per sequence GC content
    if let Some(ref gc) = r.per_seq_gc {
        let _ = writeln!(out, ">>Per sequence GC content\t{}", gc.status.lower());
        out.push_str("#GC Content\tCount\n");
        for i in 0..101 {
            let _ = writeln!(out, "{}\t{}", i, fmt_java_f64(gc.counts[i]));
        }
        out.push_str(">>END_MODULE\n");
    }

    // 7. Per base N content
    if let Some(ref nc) = r.per_base_n {
        let _ = writeln!(out, ">>Per base N content\t{}", nc.status.lower());
        out.push_str("#Base\tN-Count\n");
        for (lbl, pct) in &nc.rows {
            let _ = writeln!(out, "{}\t{}", lbl, fmt_java_f64(*pct));
        }
        out.push_str(">>END_MODULE\n");
    }

    // 8. Sequence Length Distribution
    if let Some(ref sl) = r.seq_length {
        let _ = writeln!(
            out,
            ">>Sequence Length Distribution\t{}",
            sl.status.lower()
        );
        out.push_str("#Length\tCount\n");
        for (lbl, cnt) in &sl.rows {
            let _ = writeln!(out, "{}\t{}", lbl, fmt_java_f64(*cnt));
        }
        out.push_str(">>END_MODULE\n");
    }

    // 9. Sequence Duplication Levels
    if let Some(ref dup) = r.duplication {
        let _ = writeln!(out, ">>Sequence Duplication Levels\t{}", dup.status.lower());
        let _ = writeln!(
            out,
            "#Total Deduplicated Percentage\t{}",
            fmt_java_f64(dup.total_dedup_pct)
        );
        out.push_str("#Duplication Level\tPercentage of deduplicated\tPercentage of total\n");
        for (lbl, dp, tp) in &dup.rows {
            let _ = writeln!(out, "{}\t{}\t{}", lbl, fmt_java_f64(*dp), fmt_java_f64(*tp));
        }
        out.push_str(">>END_MODULE\n");
    }

    // 10. Overrepresented sequences
    if let Some(ref ov) = r.overrepresented {
        let _ = writeln!(out, ">>Overrepresented sequences\t{}", ov.status.lower());
        if !ov.rows.is_empty() {
            out.push_str("#Sequence\tCount\tPercentage\tPossible Source\n");
            for row in &ov.rows {
                let _ = writeln!(
                    out,
                    "{}\t{}\t{}\t{}",
                    row.seq,
                    row.count,
                    fmt_java_f64(row.pct),
                    row.source
                );
            }
        }
        out.push_str(">>END_MODULE\n");
    }

    // 11. Adapter Content
    if let Some(ref ad) = r.adapters {
        let _ = writeln!(out, ">>Adapter Content\t{}", ad.status.lower());
        if !ad.too_short {
            out.push_str("#Position");
            for name in &ad.adapter_names {
                out.push('\t');
                out.push_str(name);
            }
            out.push('\n');
            for (gi, lbl) in ad.labels.iter().enumerate() {
                out.push_str(lbl);
                for a_idx in 0..ad.adapter_names.len() {
                    out.push('\t');
                    out.push_str(&fmt_java_f64(ad.enrichments[a_idx][gi]));
                }
                out.push('\n');
            }
        }
        out.push_str(">>END_MODULE\n");
    }

    // 12. Kmer Content
    if let Some(ref km) = r.kmers {
        let _ = writeln!(out, ">>Kmer Content\t{}", km.status.lower());
        if !km.rows.is_empty() {
            out.push_str("#Sequence\tCount\tPValue\tObs/Exp Max\tMax Obs/Exp Position\n");
            for row in &km.rows {
                let _ = writeln!(
                    out,
                    "{}\t{}\t{}\t{}\t{}",
                    row.seq,
                    row.scaled_count,
                    fmt_java_f32(row.pvalue),
                    fmt_java_f32(row.max_obs_exp),
                    row.max_pos_label
                );
            }
        }
        out.push_str(">>END_MODULE\n");
    }

    out
}

pub fn render_summary(r: &FinalReport) -> String {
    let mut out = String::with_capacity(1024);
    let mut add = |st: ModuleStatus, name: &str| {
        let _ = writeln!(out, "{}\t{}\t{}", st.upper(), name, r.filename);
    };
    add(ModuleStatus::Pass, "Basic Statistics");
    if let Some((st, _)) = &r.per_base_quality {
        add(*st, "Per base sequence quality");
    }
    if let Some(t) = &r.per_tile_quality {
        add(t.status, "Per tile sequence quality");
    }
    if let Some(q) = &r.per_seq_quality {
        add(q.status, "Per sequence quality scores");
    }
    if let Some((st, _)) = &r.per_base_content {
        add(*st, "Per base sequence content");
    }
    if let Some(g) = &r.per_seq_gc {
        add(g.status, "Per sequence GC content");
    }
    if let Some(n) = &r.per_base_n {
        add(n.status, "Per base N content");
    }
    if let Some(l) = &r.seq_length {
        add(l.status, "Sequence Length Distribution");
    }
    if let Some(d) = &r.duplication {
        add(d.status, "Sequence Duplication Levels");
    }
    if let Some(o) = &r.overrepresented {
        add(o.status, "Overrepresented sequences");
    }
    if let Some(a) = &r.adapters {
        add(a.status, "Adapter Content");
    }
    if let Some(k) = &r.kmers {
        add(k.status, "Kmer Content");
    }
    out
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn badge_svg(st: ModuleStatus) -> &'static str {
    match st {
        ModuleStatus::Pass => "<svg width=\"18\" height=\"18\" viewBox=\"0 0 20 20\" style=\"vertical-align:middle\"><circle cx=\"10\" cy=\"10\" r=\"9\" fill=\"#2e7d32\"/><path d=\"M5.5 10.2 L8.5 13.2 L14.8 6.8\" stroke=\"#fff\" stroke-width=\"2.2\" fill=\"none\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/></svg>",
        ModuleStatus::Warn => "<svg width=\"18\" height=\"18\" viewBox=\"0 0 20 20\" style=\"vertical-align:middle\"><circle cx=\"10\" cy=\"10\" r=\"9\" fill=\"#ed6c02\"/><rect x=\"9\" y=\"4.5\" width=\"2\" height=\"7.2\" rx=\"1\" fill=\"#fff\"/><circle cx=\"10\" cy=\"14.5\" r=\"1.25\" fill=\"#fff\"/></svg>",
        ModuleStatus::Fail => "<svg width=\"18\" height=\"18\" viewBox=\"0 0 20 20\" style=\"vertical-align:middle\"><circle cx=\"10\" cy=\"10\" r=\"9\" fill=\"#c62828\"/><path d=\"M6.5 6.5 L13.5 13.5 M13.5 6.5 L6.5 13.5\" stroke=\"#fff\" stroke-width=\"2.2\" stroke-linecap=\"round\"/></svg>",
    }
}

fn svg_line_chart(
    title: &str,
    xlabel: &str,
    x_labels: &[String],
    series: &[(&str, &str, Vec<f64>)],
    y_min: f64,
    y_max: f64,
) -> String {
    let w = 760.0f64;
    let h = 360.0f64;
    let ml = 62.0;
    let mr = 24.0;
    let mt = 36.0;
    let mb = 52.0;
    let pw = w - ml - mr;
    let ph = h - mt - mb;
    let y_span = (y_max - y_min).max(1e-9);
    let n = x_labels.len().max(1);

    let mut s = String::with_capacity(4096);
    let _ = writeln!(
        s,
        "<svg viewBox=\"0 0 {w} {h}\" width=\"760\" height=\"360\" xmlns=\"http://www.w3.org/2000/svg\" style=\"background:#fff;border:1px solid #ddd;border-radius:4px\">"
    );
    let _ = writeln!(
        s,
        "<text x=\"{}\" y=\"22\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"14\" font-weight=\"bold\" fill=\"#222\">{}</text>",
        w / 2.0,
        html_escape(title)
    );

    // Grid & Y ticks
    for t in 0..=4 {
        let frac = t as f64 / 4.0;
        let y = mt + ph * (1.0 - frac);
        let val = y_min + y_span * frac;
        let _ = writeln!(
            s,
            "<line x1=\"{ml}\" y1=\"{y:.1}\" x2=\"{}\" y2=\"{y:.1}\" stroke=\"#eee\" stroke-width=\"1\"/>",
            ml + pw
        );
        let _ = writeln!(
            s,
            "<text x=\"{}\" y=\"{:.1}\" text-anchor=\"end\" font-family=\"sans-serif\" font-size=\"10\" fill=\"#555\">{:.1}</text>",
            ml - 6.0,
            y + 3.5,
            val
        );
    }

    // Axes
    let _ = writeln!(
        s,
        "<rect x=\"{ml}\" y=\"{mt}\" width=\"{pw}\" height=\"{ph}\" fill=\"none\" stroke=\"#999\" stroke-width=\"1\"/>"
    );

    // X ticks (up to ~12 labels)
    let step = (n / 12).max(1);
    for i in (0..n).step_by(step) {
        let x = if n == 1 {
            ml + pw / 2.0
        } else {
            ml + (i as f64 / (n - 1) as f64) * pw
        };
        let _ = writeln!(
            s,
            "<text x=\"{x:.1}\" y=\"{}\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"9\" fill=\"#555\">{}</text>",
            mt + ph + 16.0,
            html_escape(&x_labels[i])
        );
    }
    let _ = writeln!(
        s,
        "<text x=\"{}\" y=\"{}\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"11\" fill=\"#333\">{}</text>",
        ml + pw / 2.0,
        h - 10.0,
        html_escape(xlabel)
    );

    // Series polylines
    for (_, color, vals) in series {
        if vals.is_empty() {
            continue;
        }
        let mut pts = String::new();
        for (i, &v) in vals.iter().enumerate() {
            let x = if vals.len() == 1 {
                ml + pw / 2.0
            } else {
                ml + (i as f64 / (vals.len() - 1) as f64) * pw
            };
            let y = mt + ph * (1.0 - ((v - y_min) / y_span).clamp(0.0, 1.0));
            let _ = write!(pts, "{x:.1},{y:.1} ");
        }
        let _ = writeln!(
            s,
            "<polyline fill=\"none\" stroke=\"{color}\" stroke-width=\"2\" points=\"{pts}\"/>"
        );
    }

    // Legend
    let mut lx = ml + 12.0;
    for (name, color, _) in series {
        let _ = writeln!(
            s,
            "<rect x=\"{lx:.1}\" y=\"{}\" width=\"10\" height=\"10\" fill=\"{color}\"/>",
            mt + 6.0
        );
        let _ = writeln!(
            s,
            "<text x=\"{:.1}\" y=\"{}\" font-family=\"sans-serif\" font-size=\"10\" fill=\"#222\">{}</text>",
            lx + 14.0,
            mt + 15.0,
            html_escape(name)
        );
        lx += 16.0 + (name.len() as f64) * 6.2 + 12.0;
    }

    s.push_str("</svg>");
    s
}

fn svg_per_base_quality(r: &FinalReport) -> String {
    let Some((_, ref rows)) = r.per_base_quality else {
        return String::new();
    };
    let w = 760.0f64;
    let h = 380.0f64;
    let ml = 54.0;
    let mr = 20.0;
    let mt = 36.0;
    let mb = 50.0;
    let pw = w - ml - mr;
    let ph = h - mt - mb;
    let max_y = rows
        .iter()
        .map(|row| row.p90.max(row.mean))
        .fold(40.0f64, f64::max)
        .ceil();
    let y_of = |v: f64| mt + ph * (1.0 - (v / max_y).clamp(0.0, 1.0));

    let mut s = String::with_capacity(8192);
    let _ = writeln!(
        s,
        "<svg viewBox=\"0 0 {w} {h}\" width=\"760\" height=\"380\" xmlns=\"http://www.w3.org/2000/svg\" style=\"background:#fff;border:1px solid #ddd;border-radius:4px\">"
    );
    // Quality bands: green >=28, yellow 20..28, red <20
    let y28 = y_of(28.0);
    let y20 = y_of(20.0);
    let _ = writeln!(
        s,
        "<rect x=\"{ml}\" y=\"{mt}\" width=\"{pw}\" height=\"{:.1}\" fill=\"#e8f5e9\"/>",
        (y28 - mt).max(0.0)
    );
    let _ = writeln!(
        s,
        "<rect x=\"{ml}\" y=\"{y28:.1}\" width=\"{pw}\" height=\"{:.1}\" fill=\"#fff8e1\"/>",
        (y20 - y28).max(0.0)
    );
    let _ = writeln!(
        s,
        "<rect x=\"{ml}\" y=\"{y20:.1}\" width=\"{pw}\" height=\"{:.1}\" fill=\"#ffebee\"/>",
        (mt + ph - y20).max(0.0)
    );
    let _ = writeln!(
        s,
        "<text x=\"{}\" y=\"22\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"14\" font-weight=\"bold\" fill=\"#222\">Quality scores across all bases ({})</text>",
        w / 2.0,
        html_escape(r.encoding.name)
    );

    let n = rows.len().max(1);
    let col_w = pw / n as f64;
    let box_w = (col_w * 0.65).clamp(2.0, 14.0);
    let mut mean_pts = String::new();
    let step = (n / 14).max(1);

    for (i, row) in rows.iter().enumerate() {
        let cx = ml + (i as f64 + 0.5) * col_w;
        let y10 = y_of(row.p10);
        let y25 = y_of(row.lower_q);
        let y50 = y_of(row.median);
        let y75 = y_of(row.upper_q);
        let y90 = y_of(row.p90);
        let ym = y_of(row.mean);
        let _ = writeln!(
            s,
            "<line x1=\"{cx:.1}\" y1=\"{y90:.1}\" x2=\"{cx:.1}\" y2=\"{y10:.1}\" stroke=\"#555\" stroke-width=\"1\"/>"
        );
        let _ = writeln!(
            s,
            "<rect x=\"{:.1}\" y=\"{y75:.1}\" width=\"{box_w:.1}\" height=\"{:.1}\" fill=\"#fdd835\" stroke=\"#444\" stroke-width=\"0.8\"/>",
            cx - box_w / 2.0,
            (y25 - y75).max(1.0)
        );
        let _ = writeln!(
            s,
            "<line x1=\"{:.1}\" y1=\"{y50:.1}\" x2=\"{:.1}\" y2=\"{y50:.1}\" stroke=\"#c62828\" stroke-width=\"1.5\"/>",
            cx - box_w / 2.0,
            cx + box_w / 2.0
        );
        let _ = write!(mean_pts, "{cx:.1},{ym:.1} ");
        if i % step == 0 {
            let _ = writeln!(
                s,
                "<text x=\"{cx:.1}\" y=\"{}\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"9\" fill=\"#444\">{}</text>",
                mt + ph + 16.0,
                html_escape(&row.label)
            );
        }
    }
    let _ = writeln!(
        s,
        "<polyline fill=\"none\" stroke=\"#1565c0\" stroke-width=\"1.8\" points=\"{mean_pts}\"/>"
    );
    let _ = writeln!(
        s,
        "<rect x=\"{ml}\" y=\"{mt}\" width=\"{pw}\" height=\"{ph}\" fill=\"none\" stroke=\"#888\" stroke-width=\"1\"/>"
    );
    s.push_str("</svg>");
    s
}

pub fn render_html(r: &FinalReport) -> String {
    let mut nav = String::new();
    let mut body = String::new();

    let mut add_section = |id: &str, title: &str, st: ModuleStatus, content: &str| {
        let _ = writeln!(
            nav,
            "<li>{} <a href=\"#{id}\">{}</a></li>",
            badge_svg(st),
            html_escape(title)
        );
        let _ = writeln!(
            body,
            "<div class=\"module\"><h2 id=\"{id}\">{} {}</h2>{content}</div>",
            badge_svg(st),
            html_escape(title)
        );
    };

    // 1. Basic Statistics
    let basic_tbl = format!(
        "<table><thead><tr><th>Measure</th><th>Value</th></tr></thead><tbody>\
        <tr><td>Filename</td><td>{}</td></tr>\
        <tr><td>File type</td><td>{}</td></tr>\
        <tr><td>Encoding</td><td>{}</td></tr>\
        <tr><td>Total Sequences</td><td>{}</td></tr>\
        <tr><td>Sequences flagged as poor quality</td><td>{}</td></tr>\
        <tr><td>Sequence length</td><td>{}</td></tr>\
        <tr><td>%GC</td><td>{}</td></tr>\
        </tbody></table>",
        html_escape(&r.filename),
        html_escape(&r.file_type),
        html_escape(r.encoding.name),
        r.total_sequences,
        r.filtered_sequences,
        html_escape(&r.seq_len_str),
        r.pct_gc
    );
    add_section("M0", "Basic Statistics", ModuleStatus::Pass, &basic_tbl);

    // 2. Per base sequence quality
    if let Some((st, _)) = &r.per_base_quality {
        let svg = svg_per_base_quality(r);
        add_section("M1", "Per base sequence quality", *st, &svg);
    }

    // 3. Per tile sequence quality
    if let Some(tile) = &r.per_tile_quality {
        let summary = format!(
            "<p>Analysed {} tiles across {} base groups.</p>",
            tile.tiles.len(),
            tile.labels.len()
        );
        add_section("M2", "Per tile sequence quality", tile.status, &summary);
    }

    // 4. Per sequence quality scores
    if let Some(psq) = &r.per_seq_quality {
        let xl: Vec<String> = psq.rows.iter().map(|(q, _)| q.to_string()).collect();
        let ys: Vec<f64> = psq.rows.iter().map(|(_, c)| *c).collect();
        let ymax = ys.iter().copied().fold(1.0f64, f64::max);
        let svg = svg_line_chart(
            "Quality score distribution over all sequences",
            "Mean Sequence Quality (Phred Score)",
            &xl,
            &[("Average Quality per read", "#c62828", ys)],
            0.0,
            ymax,
        );
        add_section("M3", "Per sequence quality scores", psq.status, &svg);
    }

    // 5. Per base sequence content
    if let Some((st, rows)) = &r.per_base_content {
        let xl: Vec<String> = rows.iter().map(|x| x.label.clone()).collect();
        let svg = svg_line_chart(
            "Sequence content across all bases",
            "Position in read (bp)",
            &xl,
            &[
                ("%T", "#d32f2f", rows.iter().map(|x| x.t).collect()),
                ("%C", "#1976d2", rows.iter().map(|x| x.c).collect()),
                ("%A", "#388e3c", rows.iter().map(|x| x.a).collect()),
                ("%G", "#212121", rows.iter().map(|x| x.g).collect()),
            ],
            0.0,
            100.0,
        );
        add_section("M4", "Per base sequence content", *st, &svg);
    }

    // 6. Per sequence GC content
    if let Some(gc) = &r.per_seq_gc {
        let xl: Vec<String> = (0..101).map(|i| i.to_string()).collect();
        let ymax = gc
            .counts
            .iter()
            .chain(gc.theoretical.iter())
            .copied()
            .fold(1.0f64, f64::max);
        let svg = svg_line_chart(
            "GC distribution over all sequences",
            "Mean GC content (%)",
            &xl,
            &[
                ("GC count per read", "#c62828", gc.counts.to_vec()),
                ("Theoretical Distribution", "#1565c0", gc.theoretical.to_vec()),
            ],
            0.0,
            ymax,
        );
        add_section("M5", "Per sequence GC content", gc.status, &svg);
    }

    // 7. Per base N content
    if let Some(nc) = &r.per_base_n {
        let xl: Vec<String> = nc.rows.iter().map(|(l, _)| l.clone()).collect();
        let ys: Vec<f64> = nc.rows.iter().map(|(_, v)| *v).collect();
        let svg = svg_line_chart(
            "N content across all bases",
            "Position in read (bp)",
            &xl,
            &[("%N", "#c62828", ys)],
            0.0,
            100.0,
        );
        add_section("M6", "Per base N content", nc.status, &svg);
    }

    // 8. Sequence Length Distribution
    if let Some(sl) = &r.seq_length {
        let xl: Vec<String> = sl.rows.iter().map(|(l, _)| l.clone()).collect();
        let ys: Vec<f64> = sl.rows.iter().map(|(_, v)| *v).collect();
        let ymax = ys.iter().copied().fold(1.0f64, f64::max);
        let svg = svg_line_chart(
            "Distribution of sequence lengths over all sequences",
            "Sequence Length (bp)",
            &xl,
            &[("Sequence Length", "#c62828", ys)],
            0.0,
            ymax,
        );
        add_section("M7", "Sequence Length Distribution", sl.status, &svg);
    }

    // 9. Sequence Duplication Levels
    if let Some(dup) = &r.duplication {
        let xl: Vec<String> = dup.rows.iter().map(|(l, _, _)| l.clone()).collect();
        let title = format!(
            "Percent of seqs remaining if deduplicated {:.2}%",
            dup.total_dedup_pct
        );
        let svg = svg_line_chart(
            &title,
            "Sequence Duplication Level",
            &xl,
            &[
                (
                    "% Deduplicated sequences",
                    "#c62828",
                    dup.rows.iter().map(|(_, d, _)| *d).collect(),
                ),
                (
                    "% Total sequences",
                    "#1565c0",
                    dup.rows.iter().map(|(_, _, t)| *t).collect(),
                ),
            ],
            0.0,
            100.0,
        );
        add_section("M8", "Sequence Duplication Levels", dup.status, &svg);
    }

    // 10. Overrepresented sequences
    if let Some(ov) = &r.overrepresented {
        let content = if ov.rows.is_empty() {
            "<p>No overrepresented sequences</p>".to_string()
        } else {
            let mut tbl = String::from(
                "<table><thead><tr><th>Sequence</th><th>Count</th><th>Percentage</th><th>Possible Source</th></tr></thead><tbody>",
            );
            for row in &ov.rows {
                let _ = write!(
                    tbl,
                    "<tr><td><code>{}</code></td><td>{}</td><td>{:.4}</td><td>{}</td></tr>",
                    html_escape(&row.seq),
                    row.count,
                    row.pct,
                    html_escape(&row.source)
                );
            }
            tbl.push_str("</tbody></table>");
            tbl
        };
        add_section("M9", "Overrepresented sequences", ov.status, &content);
    }

    // 11. Adapter Content
    if let Some(ad) = &r.adapters {
        let content = if ad.too_short {
            "<p>Can't analyse adapters as read length is too short</p>".to_string()
        } else {
            let palette = ["#c62828", "#1565c0", "#2e7d32", "#6a1b9a", "#ef6c00"];
            let series: Vec<(&str, &str, Vec<f64>)> = ad
                .adapter_names
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    (
                        name.as_str(),
                        palette[i % palette.len()],
                        ad.enrichments[i].clone(),
                    )
                })
                .collect();
            svg_line_chart(
                "% Adapter",
                "Position in read (bp)",
                &ad.labels,
                &series,
                0.0,
                100.0,
            )
        };
        add_section("M10", "Adapter Content", ad.status, &content);
    }

    // 12. Kmer Content
    if let Some(km) = &r.kmers {
        let content = if km.rows.is_empty() {
            "<p>No overrepresented Kmers</p>".to_string()
        } else {
            let palette = [
                "#c62828", "#1565c0", "#2e7d32", "#6a1b9a", "#ef6c00", "#00838f",
            ];
            let top6: Vec<(&str, &str, Vec<f64>)> = km
                .rows
                .iter()
                .take(6)
                .enumerate()
                .map(|(i, row)| {
                    (
                        row.seq.as_str(),
                        palette[i % palette.len()],
                        row.obs_exp_positions.iter().map(|&v| v as f64).collect(),
                    )
                })
                .collect();
            let ymax = top6
                .iter()
                .flat_map(|(_, _, v)| v.iter().copied())
                .fold(5.0f64, f64::max);
            let mut out = svg_line_chart(
                "Relative enrichment over read length",
                "Position in read (bp)",
                &km.labels,
                &top6,
                0.0,
                ymax,
            );
            out.push_str(
                "<table><thead><tr><th>Sequence</th><th>Count</th><th>PValue</th><th>Obs/Exp Max</th><th>Max Obs/Exp Position</th></tr></thead><tbody>",
            );
            for row in &km.rows {
                let _ = write!(
                    out,
                    "<tr><td><code>{}</code></td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
                    html_escape(&row.seq),
                    row.scaled_count,
                    fmt_java_f32(row.pvalue),
                    fmt_java_f32(row.max_obs_exp),
                    html_escape(&row.max_pos_label)
                );
            }
            out.push_str("</tbody></table>");
            out
        };
        add_section("M11", "Kmer Content", km.status, &content);
    }

    format!(
        "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\"><title>{} FastQC Report</title>\
        <style>\
        body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;margin:0;color:#222;background:#fafafa}}\
        header{{background:#1b365d;color:#fff;padding:14px 24px;display:flex;justify-content:space-between;align-items:center}}\
        header h1{{margin:0;font-size:20px}}\
        .wrap{{display:flex;min-height:calc(100vh - 54px)}}\
        nav{{width:270px;background:#fff;border-right:1px solid #e0e0e0;padding:16px;position:sticky;top:0;height:100vh;overflow:auto;box-sizing:border-box}}\
        nav ul{{list-style:none;padding:0;margin:0}}\
        nav li{{margin:8px 0;font-size:13px}}\
        nav a{{color:#1565c0;text-decoration:none}}\
        main{{flex:1;padding:24px 32px;max-width:920px}}\
        .module{{background:#fff;border:1px solid #e0e0e0;border-radius:6px;padding:18px 22px;margin-bottom:22px}}\
        .module h2{{margin-top:0;font-size:17px;border-bottom:1px solid #eee;padding-bottom:8px}}\
        table{{border-collapse:collapse;width:100%;font-size:13px;margin-top:10px}}\
        th,td{{border:1px solid #e0e0e0;padding:6px 10px;text-align:left}}\
        th{{background:#f5f5f5}}\
        </style></head>\
        <body>\
        <header><h1>FastQC Report</h1><span>{} (FastQC v0.11.2 / fastqc-fast)</span></header>\
        <div class=\"wrap\"><nav><h3>Summary</h3><ul>{nav}</ul></nav><main>{body}</main></div>\
        </body></html>\n",
        html_escape(&r.filename),
        html_escape(&r.filename)
    )
}

// --- Minimal zero-dependency CRC32, PNG encoder, and PKZIP writer ---

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn png_chunk(chunk_type: &[u8; 4], data: &[u8], out: &mut Vec<u8>) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let mut crc_buf = Vec::with_capacity(4 + data.len());
    crc_buf.extend_from_slice(chunk_type);
    crc_buf.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_buf).to_be_bytes());
}

fn make_solid_png(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
    let mut out = Vec::with_capacity(128);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(2); // RGB
    ihdr.push(0);
    ihdr.push(0);
    ihdr.push(0);
    png_chunk(b"IHDR", &ihdr, &mut out);

    let mut raw = Vec::with_capacity((h * (1 + w * 3)) as usize);
    for _ in 0..h {
        raw.push(0); // filter none
        for _ in 0..w {
            raw.extend_from_slice(&rgb);
        }
    }
    let mut z = ZlibEncoder::new(Vec::new(), Compression::fast());
    let _ = z.write_all(&raw);
    let compressed = z.finish().unwrap_or_default();
    png_chunk(b"IDAT", &compressed, &mut out);
    png_chunk(b"IEND", &[], &mut out);
    out
}

struct ZipEntryMeta {
    name: Vec<u8>,
    crc: u32,
    comp_size: u32,
    uncomp_size: u32,
    method: u16,
    local_offset: u32,
}

struct SimpleZipWriter {
    buf: Vec<u8>,
    entries: Vec<ZipEntryMeta>,
}

impl SimpleZipWriter {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(64 * 1024),
            entries: Vec::new(),
        }
    }

    fn add_dir(&mut self, name: &str) {
        self.add_raw(name, &[], 0);
    }

    fn add_file(&mut self, name: &str, data: &[u8]) {
        if data.len() < 64 {
            self.add_raw(name, data, 0);
        } else {
            let mut enc = DeflateEncoder::new(Vec::new(), Compression::fast());
            let _ = enc.write_all(data);
            let comp = enc.finish().unwrap_or_default();
            if comp.len() < data.len() {
                self.add_compressed(name, data, &comp, 8);
            } else {
                self.add_raw(name, data, 0);
            }
        }
    }

    fn add_raw(&mut self, name: &str, data: &[u8], method: u16) {
        self.add_compressed(name, data, data, method);
    }

    fn add_compressed(&mut self, name: &str, orig: &[u8], payload: &[u8], method: u16) {
        let name_bytes = name.as_bytes().to_vec();
        let crc = crc32(orig);
        let local_offset = self.buf.len() as u32;
        let comp_size = payload.len() as u32;
        let uncomp_size = orig.len() as u32;

        // Local file header
        self.buf.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        self.buf.extend_from_slice(&20u16.to_le_bytes()); // version needed
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // flags
        self.buf.extend_from_slice(&method.to_le_bytes());
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // mod time
        self.buf.extend_from_slice(&0x5421u16.to_le_bytes()); // mod date
        self.buf.extend_from_slice(&crc.to_le_bytes());
        self.buf.extend_from_slice(&comp_size.to_le_bytes());
        self.buf.extend_from_slice(&uncomp_size.to_le_bytes());
        self.buf
            .extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // extra len
        self.buf.extend_from_slice(&name_bytes);
        self.buf.extend_from_slice(payload);

        self.entries.push(ZipEntryMeta {
            name: name_bytes,
            crc,
            comp_size,
            uncomp_size,
            method,
            local_offset,
        });
    }

    fn finish(mut self) -> Vec<u8> {
        let cd_offset = self.buf.len() as u32;
        for e in &self.entries {
            self.buf.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            self.buf.extend_from_slice(&20u16.to_le_bytes()); // version made by
            self.buf.extend_from_slice(&20u16.to_le_bytes()); // version needed
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // flags
            self.buf.extend_from_slice(&e.method.to_le_bytes());
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // mod time
            self.buf.extend_from_slice(&0x5421u16.to_le_bytes()); // mod date
            self.buf.extend_from_slice(&e.crc.to_le_bytes());
            self.buf.extend_from_slice(&e.comp_size.to_le_bytes());
            self.buf.extend_from_slice(&e.uncomp_size.to_le_bytes());
            self.buf
                .extend_from_slice(&(e.name.len() as u16).to_le_bytes());
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // extra
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // comment
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // disk
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // int attr
            self.buf.extend_from_slice(&0u32.to_le_bytes()); // ext attr
            self.buf.extend_from_slice(&e.local_offset.to_le_bytes());
            self.buf.extend_from_slice(&e.name);
        }
        let cd_size = (self.buf.len() as u32) - cd_offset;
        let count = self.entries.len() as u16;

        // End of central directory record
        self.buf.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        self.buf.extend_from_slice(&0u16.to_le_bytes());
        self.buf.extend_from_slice(&0u16.to_le_bytes());
        self.buf.extend_from_slice(&count.to_le_bytes());
        self.buf.extend_from_slice(&count.to_le_bytes());
        self.buf.extend_from_slice(&cd_size.to_le_bytes());
        self.buf.extend_from_slice(&cd_offset.to_le_bytes());
        self.buf.extend_from_slice(&0u16.to_le_bytes());
        self.buf
    }
}

pub fn write_reports(
    report: &FinalReport,
    base_path: &Path, // <dir>/<stem>_fastqc
    folder_name: &str,
    extract: bool,
) -> io::Result<()> {
    let data_txt = render_fastqc_data(report);
    let summary_txt = render_summary(report);
    let html = render_html(report);

    let html_path = base_path.with_extension("html");
    let zip_path = base_path.with_extension("zip");

    fs::write(&html_path, html.as_bytes())?;

    let tick_png = make_solid_png(16, 16, [46, 125, 50]);
    let warn_png = make_solid_png(16, 16, [237, 108, 2]);
    let err_png = make_solid_png(16, 16, [198, 40, 40]);
    let icon_png = make_solid_png(16, 16, [27, 54, 93]);
    let chart_png = make_solid_png(16, 16, [245, 245, 245]);

    let mut image_names: Vec<&str> = Vec::new();
    if report.per_base_quality.is_some() {
        image_names.push("per_base_quality.png");
    }
    if report.per_tile_quality.is_some() {
        image_names.push("per_tile_quality.png");
    }
    if report.per_seq_quality.is_some() {
        image_names.push("per_sequence_quality.png");
    }
    if report.per_base_content.is_some() {
        image_names.push("per_base_sequence_content.png");
    }
    if report.per_seq_gc.is_some() {
        image_names.push("per_sequence_gc_content.png");
    }
    if report.per_base_n.is_some() {
        image_names.push("per_base_n_content.png");
    }
    if report.seq_length.is_some() {
        image_names.push("sequence_length_distribution.png");
    }
    if report.duplication.is_some() {
        image_names.push("duplication_levels.png");
    }
    if let Some(ref ad) = report.adapters {
        if !ad.too_short {
            image_names.push("adapter_content.png");
        }
    }
    if let Some(ref km) = report.kmers {
        if !km.rows.is_empty() {
            image_names.push("kmer_profiles.png");
        }
    }

    let mut zw = SimpleZipWriter::new();
    zw.add_dir(&format!("{}/", folder_name));
    zw.add_dir(&format!("{}/Icons/", folder_name));
    zw.add_dir(&format!("{}/Images/", folder_name));
    zw.add_file(&format!("{}/Icons/fastqc_icon.png", folder_name), &icon_png);
    zw.add_file(&format!("{}/Icons/warning.png", folder_name), &warn_png);
    zw.add_file(&format!("{}/Icons/error.png", folder_name), &err_png);
    zw.add_file(&format!("{}/Icons/tick.png", folder_name), &tick_png);
    zw.add_file(
        &format!("{}/summary.txt", folder_name),
        summary_txt.as_bytes(),
    );
    for img in &image_names {
        zw.add_file(&format!("{}/Images/{}", folder_name, img), &chart_png);
    }
    zw.add_file(
        &format!("{}/fastqc_report.html", folder_name),
        html.as_bytes(),
    );
    zw.add_file(
        &format!("{}/fastqc_data.txt", folder_name),
        data_txt.as_bytes(),
    );

    let zip_bytes = zw.finish();
    let mut zf = File::create(&zip_path)?;
    zf.write_all(&zip_bytes)?;

    if extract {
        fs::create_dir_all(base_path.join("Icons"))?;
        fs::create_dir_all(base_path.join("Images"))?;
        fs::write(base_path.join("Icons/fastqc_icon.png"), &icon_png)?;
        fs::write(base_path.join("Icons/warning.png"), &warn_png)?;
        fs::write(base_path.join("Icons/error.png"), &err_png)?;
        fs::write(base_path.join("Icons/tick.png"), &tick_png)?;
        fs::write(base_path.join("summary.txt"), summary_txt.as_bytes())?;
        fs::write(base_path.join("fastqc_data.txt"), data_txt.as_bytes())?;
        fs::write(base_path.join("fastqc_report.html"), html.as_bytes())?;
        for img in &image_names {
            fs::write(base_path.join("Images").join(img), &chart_png)?;
        }
    }

    Ok(())
}
