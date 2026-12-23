use std::io::{self, Write};

/// Format a floating-point metric matching Picard's `FormatUtil` (`DecimalFormat("0.######")` in US/C locale):
/// - NaN or infinite -> `?`
/// - Up to 6 decimal places, stripping trailing zeros and trailing `.`
pub fn format_picard_float(val: f64) -> String {
    if val.is_nan() || val.is_infinite() {
        return "?".to_string();
    }
    let rounded = (val * 1_000_000.0).round() / 1_000_000.0;
    let clean = if rounded == 0.0 { 0.0 } else { rounded };
    let mut s = format!("{:.6}", clean);
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    if s == "-0" {
        "0".to_string()
    } else {
        s
    }
}

pub fn write_picard_metrics_header<W: Write>(
    w: &mut W,
    cmd_line: &str,
    metrics_class: &str,
) -> io::Result<()> {
    writeln!(w, "## htsjdk.samtools.metrics.StringHeader")?;
    writeln!(w, "# {}", cmd_line)?;
    writeln!(w, "## htsjdk.samtools.metrics.StringHeader")?;
    writeln!(w, "# Started on: 2026-01-01 00:00:00 UTC")?;
    writeln!(w)?;
    writeln!(w, "## METRICS CLASS\t{}", metrics_class)?;
    Ok(())
}

/// Lander-Waterman library size estimation matching Picard `DuplicationMetrics.estimateLibrarySize`:
/// Given `read_pairs` (N = examined - optical_dups) and `unique_read_pairs` (C = examined - all_pair_dups),
/// solves `C / X = 1 - exp(-N / X)` for `X`.
pub fn estimate_library_size(read_pairs: i64, unique_read_pairs: i64) -> Option<i64> {
    let read_pair_duplicates = read_pairs - unique_read_pairs;
    if read_pairs > 0 && read_pair_duplicates > 0 {
        let c = unique_read_pairs as f64;
        let x = read_pairs as f64;
        if c <= 0.0 {
            return None;
        }
        let f = |n: f64| -> f64 { c / n - 1.0 + (-x / n).exp() };
        let mut m = 1.0f64;
        let mut big_m = 100.0f64;
        if c >= x || f(m * c) < 0.0 {
            return None;
        }
        while f(big_m * c) >= 0.0 {
            big_m *= 10.0;
            if big_m > 1e15 {
                return None;
            }
        }
        for _ in 0..40 {
            let r = (m + big_m) / 2.0;
            let u = f(r * c);
            if u == 0.0 {
                m = r;
                big_m = r;
                break;
            } else if u > 0.0 {
                m = r;
            } else {
                big_m = r;
            }
        }
        Some((c * (m + big_m) / 2.0) as i64)
    } else {
        None
    }
}
