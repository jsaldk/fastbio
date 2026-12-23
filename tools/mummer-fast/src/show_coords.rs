use crate::delta::{read_delta, DeltaFile};
use crate::delta_filter::{filter_delta, DeltaFilterOpts};
use std::io::{self, BufWriter, Write};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct ShowCoordsOpts {
    pub merge_blocks: bool, // -b
    pub btab: bool,         // -B
    pub show_cov: bool,     // -c
    pub show_dir: bool,     // -d
    pub global_lis: bool,   // -g
    pub no_header: bool,    // -H
    pub min_idy: f32,       // -I
    pub knockout: bool,     // -k
    pub show_len: bool,     // -l
    pub min_len: i64,       // -L
    pub overlap_ann: bool,  // -o
    pub sort_qry: bool,     // -q
    pub sort_ref: bool,     // -r
    pub tab_delim: bool,    // -T
    pub delta_path: String,
}

impl Default for ShowCoordsOpts {
    fn default() -> Self {
        Self {
            merge_blocks: false,
            btab: false,
            show_cov: false,
            show_dir: false,
            global_lis: false,
            no_header: false,
            min_idy: 0.0,
            knockout: false,
            show_len: false,
            min_len: 0,
            overlap_ann: false,
            sort_qry: false,
            sort_ref: false,
            tab_delim: false,
            delta_path: String::new(),
        }
    }
}

pub fn print_help() {
    println!(
        "show-coords (mummer-fast v0.1.0)\n\
         Display alignment coordinate tables from a MUMmer .delta file.\n\n\
         Usage: show-coords [options] <deltafile>\n\n\
         Options:\n\
         \x20 -b          merge overlapping alignments and hide identity\n\
         \x20 -B          output in btab format\n\
         \x20 -c          include percent coverage columns\n\
         \x20 -d          display alignment direction in FRM columns\n\
         \x20 -g          filter to 1-to-1 global LIS before display\n\
         \x20 -H          omit header lines\n\
         \x20 -I <float>  minimum percent identity to display\n\
         \x20 -k          knockout overlapping lower-scoring alignments (PROMER)\n\
         \x20 -l          include sequence length columns\n\
         \x20 -L <int>    minimum alignment length to display\n\
         \x20 -o          annotate maximal sequence overlaps ([BEGIN]/[END]/[CONTAINS]/[IDENTITY])\n\
         \x20 -q          sort output by query ID and coordinates\n\
         \x20 -r          sort output by reference ID and coordinates\n\
         \x20 -T          tab-delimited output\n\
         \x20 -h          show this help"
    );
}

pub fn parse_args(args: &[String]) -> Result<Option<ShowCoordsOpts>, String> {
    let mut opts = ShowCoordsOpts::default();
    let mut pos: Vec<String> = Vec::new();
    let mut i = 0;

    while i < args.len() {
        let a = args[i].as_str();
        if a == "-h" || a == "--help" {
            print_help();
            return Ok(None);
        } else if a == "-I" || a == "-L" {
            i += 1;
            let v = args
                .get(i)
                .ok_or_else(|| format!("missing argument for {}", a))?;
            if a == "-I" {
                opts.min_idy = v
                    .parse::<f32>()
                    .map_err(|_| format!("invalid -I value '{}'", v))?;
            } else {
                opts.min_len = v
                    .parse::<i64>()
                    .map_err(|_| format!("invalid -L value '{}'", v))?;
            }
        } else if a.starts_with('-') && a.len() > 1 && !a.starts_with("--") {
            let bytes = a.as_bytes();
            let mut j = 1;
            while j < bytes.len() {
                match bytes[j] {
                    b'b' => opts.merge_blocks = true,
                    b'B' => opts.btab = true,
                    b'c' => opts.show_cov = true,
                    b'd' => opts.show_dir = true,
                    b'g' => opts.global_lis = true,
                    b'H' => opts.no_header = true,
                    b'k' => opts.knockout = true,
                    b'l' => opts.show_len = true,
                    b'o' => opts.overlap_ann = true,
                    b'q' => {
                        opts.sort_qry = true;
                        opts.sort_ref = false;
                    }
                    b'r' => {
                        opts.sort_ref = true;
                        opts.sort_qry = false;
                    }
                    b'T' => opts.tab_delim = true,
                    b'w' => {
                        // Hidden legacy flag accepted silently for compatibility
                    }
                    b'h' => {
                        print_help();
                        return Ok(None);
                    }
                    b'I' | b'L' => {
                        let rest = &a[j + 1..];
                        let val_str = if !rest.is_empty() {
                            rest
                        } else {
                            i += 1;
                            args.get(i)
                                .ok_or_else(|| format!("missing argument for -{}", bytes[j] as char))?
                                .as_str()
                        };
                        if bytes[j] == b'I' {
                            opts.min_idy = val_str
                                .parse::<f32>()
                                .map_err(|_| format!("invalid -I value '{}'", val_str))?;
                        } else {
                            opts.min_len = val_str
                                .parse::<i64>()
                                .map_err(|_| format!("invalid -L value '{}'", val_str))?;
                        }
                        break;
                    }
                    c => return Err(format!("unknown show-coords option '-{}'", c as char)),
                }
                j += 1;
            }
        } else if a.starts_with('-') {
            return Err(format!("unknown show-coords option '{}'", a));
        } else {
            pos.push(args[i].clone());
        }
        i += 1;
    }

    if pos.len() != 1 {
        return Err("show-coords requires exactly one <deltafile> argument".to_string());
    }
    opts.delta_path = pos.into_iter().next().unwrap();
    Ok(Some(opts))
}

#[derive(Clone)]
struct CoordRow {
    s1: i64,
    e1: i64,
    s2: i64,
    e2: i64,
    len1: i64,
    len2: i64,
    idy: f32,
    sim: f32,
    stp: f32,
    len_r: i64,
    len_q: i64,
    cov_r: f32,
    cov_q: f32,
    frm_r: i32,
    frm_q: i32,
    ref_id: String,
    qry_id: String,
    orig_idx: usize,
}

impl CoordRow {
    fn lo1(&self) -> i64 {
        self.s1.min(self.e1)
    }
    fn hi1(&self) -> i64 {
        self.s1.max(self.e1)
    }
    fn lo2(&self) -> i64 {
        self.s2.min(self.e2)
    }
    fn hi2(&self) -> i64 {
        self.s2.max(self.e2)
    }
}

pub fn write_coords<W: Write>(
    delta: &DeltaFile,
    opts: &ShowCoordsOpts,
    out: &mut W,
) -> Result<(), String> {
    let is_promer = delta.data_type == "PROMER";
    let show_dir = opts.show_dir || is_promer;

    let mut delta_work;
    let delta_ref: &DeltaFile = if opts.global_lis {
        delta_work = delta.clone();
        let df_opts = DeltaFilterOpts {
            one_to_one: false,
            global: true,
            many_to_many: false,
            qry_lis: false,
            ref_lis: false,
            min_idy: 0.0,
            min_len: 0,
            min_uniq: 0.0,
            max_olap: 100.0,
            delta_path: String::new(),
        };
        filter_delta(&mut delta_work, &df_opts);
        &delta_work
    } else {
        delta
    };

    let mut rows: Vec<CoordRow> = Vec::new();
    let mut seq_idx = 0usize;

    for rec in &delta_ref.records {
        let mut rec_rows: Vec<CoordRow> = Vec::new();
        for aln in &rec.aligns {
            let len1 = aln.len_r();
            let len2 = aln.len_q();
            let idy = aln.idy_f32();
            let sim = aln.sim_f32();
            let stp = aln.stp_f32();
            if idy < opts.min_idy || len1 < opts.min_len || len2 < opts.min_len {
                continue;
            }
            let cov_r = (len1 as f32 / rec.ref_len as f32) * 100.0;
            let cov_q = (len2 as f32 / rec.qry_len as f32) * 100.0;
            rec_rows.push(CoordRow {
                s1: aln.s_r,
                e1: aln.e_r,
                s2: aln.s_q,
                e2: aln.e_q,
                len1,
                len2,
                idy,
                sim,
                stp,
                len_r: rec.ref_len,
                len_q: rec.qry_len,
                cov_r,
                cov_q,
                frm_r: aln.frame_r(),
                frm_q: aln.frame_q(),
                ref_id: rec.ref_id.clone(),
                qry_id: rec.qry_id.clone(),
                orig_idx: seq_idx,
            });
            seq_idx += 1;
        }

        if opts.merge_blocks && !rec_rows.is_empty() {
            rec_rows = merge_overlapping_rows(rec_rows);
        }
        rows.extend(rec_rows);
    }

    if opts.sort_ref {
        rows.sort_by(|a, b| {
            a.ref_id
                .cmp(&b.ref_id)
                .then_with(|| a.s1.cmp(&b.s1))
                .then_with(|| a.e1.cmp(&b.e1))
                .then_with(|| a.orig_idx.cmp(&b.orig_idx))
        });
    } else if opts.sort_qry {
        rows.sort_by(|a, b| {
            a.qry_id
                .cmp(&b.qry_id)
                .then_with(|| a.s2.cmp(&b.s2))
                .then_with(|| a.e2.cmp(&b.e2))
                .then_with(|| a.orig_idx.cmp(&b.orig_idx))
        });
    }

    if opts.btab {
        let date_str = current_date_btab();
        for r in &rows {
            let strand = if r.frm_q >= 0 { "Plus" } else { "Minus" };
            let span = r.len1.max(r.len2);
            writeln!(
                out,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{}\t0\t0\tNULL\t0\t{}\t{}\t0\t0",
                r.qry_id,
                date_str,
                r.len_q,
                delta_ref.data_type,
                delta_ref.ref_path,
                r.ref_id,
                r.s2,
                r.e2,
                r.s1,
                r.e1,
                r.idy,
                r.sim,
                span,
                strand,
                r.len_r
            )
            .map_err(|e| e.to_string())?;
        }
        return Ok(());
    }

    if !opts.no_header {
        writeln!(out, "{} {}", delta_ref.ref_path, delta_ref.qry_path)
            .map_err(|e| e.to_string())?;
        writeln!(out, "{}\n", delta_ref.data_type).map_err(|e| e.to_string())?;

        if opts.tab_delim {
            let mut hdr = String::from("[S1]\t[E1]\t[S2]\t[E2]\t[LEN 1]\t[LEN 2]");
            if !opts.merge_blocks {
                hdr.push_str("\t[% IDY]");
                if is_promer {
                    hdr.push_str("\t[% SIM]\t[% STP]");
                }
            }
            if opts.show_len {
                hdr.push_str("\t[LEN R]\t[LEN Q]");
            }
            if opts.show_cov {
                hdr.push_str("\t[COV R]\t[COV Q]");
            }
            if show_dir {
                hdr.push_str("\t[FRM]");
            }
            hdr.push_str("\t[TAGS]");
            writeln!(out, "{}", hdr).map_err(|e| e.to_string())?;
        } else {
            let mut hdr = String::from("    [S1]     [E1]  |     [S2]     [E2]  |  [LEN 1]  [LEN 2]  |");
            let mut bar_len: usize = 62;
            if !opts.merge_blocks {
                hdr.push_str("  [% IDY]  |");
                bar_len += 12;
                if is_promer {
                    hdr.push_str("  [% SIM]  [% STP]  |");
                    bar_len += 21;
                }
            }
            if opts.show_len {
                hdr.push_str("  [LEN R]  [LEN Q]  |");
                bar_len += 21;
            }
            if opts.show_cov {
                hdr.push_str("  [COV R]  [COV Q]  |");
                bar_len += 21;
            }
            if show_dir {
                hdr.push_str(" [FRM] ");
                bar_len += 7;
            }
            hdr.push_str(" [TAGS]");
            bar_len += 11;
            writeln!(out, "{}", hdr).map_err(|e| e.to_string())?;
            writeln!(out, "{}", "=".repeat(bar_len)).map_err(|e| e.to_string())?;
        }
    }

    for r in &rows {
        let ov_tag = if opts.overlap_ann {
            overlap_annotation(r)
        } else {
            ""
        };

        if opts.tab_delim {
            write!(
                out,
                "{}\t{}\t{}\t{}\t{}\t{}",
                r.s1, r.e1, r.s2, r.e2, r.len1, r.len2
            )
            .map_err(|e| e.to_string())?;
            if !opts.merge_blocks {
                write!(out, "\t{:.2}", r.idy).map_err(|e| e.to_string())?;
                if is_promer {
                    write!(out, "\t{:.2}\t{:.2}", r.sim, r.stp).map_err(|e| e.to_string())?;
                }
            }
            if opts.show_len {
                write!(out, "\t{}\t{}", r.len_r, r.len_q).map_err(|e| e.to_string())?;
            }
            if opts.show_cov {
                write!(out, "\t{:.2}\t{:.2}", r.cov_r, r.cov_q).map_err(|e| e.to_string())?;
            }
            if show_dir {
                write!(out, "\t{}\t{}", r.frm_r, r.frm_q).map_err(|e| e.to_string())?;
            }
            if opts.overlap_ann {
                writeln!(out, "\t{}\t{}\t{}", r.ref_id, r.qry_id, ov_tag)
                    .map_err(|e| e.to_string())?;
            } else {
                writeln!(out, "\t{}\t{}", r.ref_id, r.qry_id).map_err(|e| e.to_string())?;
            }
        } else {
            write!(
                out,
                "{:>8} {:>8}  | {:>8} {:>8}  | {:>8} {:>8}  |",
                r.s1, r.e1, r.s2, r.e2, r.len1, r.len2
            )
            .map_err(|e| e.to_string())?;
            if !opts.merge_blocks {
                write!(out, " {:>8.2}  |", r.idy).map_err(|e| e.to_string())?;
                if is_promer {
                    write!(out, " {:>8.2} {:>8.2}  |", r.sim, r.stp).map_err(|e| e.to_string())?;
                }
            }
            if opts.show_len {
                write!(out, " {:>8} {:>8}  |", r.len_r, r.len_q).map_err(|e| e.to_string())?;
            }
            if opts.show_cov {
                write!(out, " {:>8.2} {:>8.2}  |", r.cov_r, r.cov_q).map_err(|e| e.to_string())?;
            }
            if show_dir {
                write!(out, " {:>2} {:>2} ", r.frm_r, r.frm_q).map_err(|e| e.to_string())?;
            }
            if opts.overlap_ann {
                writeln!(out, " {}\t{}\t{}", r.ref_id, r.qry_id, ov_tag)
                    .map_err(|e| e.to_string())?;
            } else {
                writeln!(out, " {}\t{}", r.ref_id, r.qry_id).map_err(|e| e.to_string())?;
            }
        }
    }

    Ok(())
}

fn overlap_annotation(r: &CoordRow) -> &'static str {
    let lo1 = r.lo1();
    let hi1 = r.hi1();
    let lo2 = r.lo2();
    let hi2 = r.hi2();

    // 5% overhang tolerance matching MUMmer 3 show-coords -o
    let tol1 = 0.05 * (r.len1 as f64);
    let tol2 = 0.05 * (r.len2 as f64);

    let r_beg = ((lo1 - 1) as f64) <= tol1;
    let r_end = ((r.len_r - hi1) as f64) <= tol1;
    let q_beg = ((lo2 - 1) as f64) <= tol2;
    let q_end = ((r.len_q - hi2) as f64) <= tol2;

    if r_beg && r_end && q_beg && q_end {
        "[IDENTITY]"
    } else if q_beg && q_end {
        "[CONTAINS]"
    } else if r_beg && r_end {
        "[CONTAINED]"
    } else if r.frm_q >= 0 {
        if r_beg && q_end {
            "[BEGIN]"
        } else if r_end && q_beg {
            "[END]"
        } else {
            ""
        }
    } else if r_beg && q_beg {
        "[BEGIN]"
    } else if r_end && q_end {
        "[END]"
    } else {
        ""
    }
}

fn merge_overlapping_rows(mut rows: Vec<CoordRow>) -> Vec<CoordRow> {
    // Normalize each row to ascending [lo1, hi1] and [lo2, hi2]
    for r in &mut rows {
        let (a, b) = (r.lo1(), r.hi1());
        let (c, d) = (r.lo2(), r.hi2());
        r.s1 = a;
        r.e1 = b;
        r.s2 = c;
        r.e2 = d;
        r.len1 = b - a + 1;
        r.len2 = d - c + 1;
    }

    // Iteratively merge pairs that overlap on BOTH reference and query
    let mut changed = true;
    while changed {
        changed = false;
        let mut i = 0;
        while i < rows.len() {
            let mut j = i + 1;
            while j < rows.len() {
                let ov_r = rows[i].s1 <= rows[j].e1 && rows[j].s1 <= rows[i].e1;
                let ov_q = rows[i].s2 <= rows[j].e2 && rows[j].s2 <= rows[i].e2;
                if ov_r && ov_q {
                    rows[i].s1 = rows[i].s1.min(rows[j].s1);
                    rows[i].e1 = rows[i].e1.max(rows[j].e1);
                    rows[i].s2 = rows[i].s2.min(rows[j].s2);
                    rows[i].e2 = rows[i].e2.max(rows[j].e2);
                    rows[i].len1 = rows[i].e1 - rows[i].s1 + 1;
                    rows[i].len2 = rows[i].e2 - rows[i].s2 + 1;
                    rows[i].cov_r = (rows[i].len1 as f32 / rows[i].len_r as f32) * 100.0;
                    rows[i].cov_q = (rows[i].len2 as f32 / rows[i].len_q as f32) * 100.0;
                    rows.remove(j);
                    changed = true;
                } else {
                    j += 1;
                }
            }
            i += 1;
        }
    }
    rows
}

fn current_date_btab() -> String {
    // Format: "Mon DD YYYY" via libc localtime without external crates
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    // Civil date from Unix epoch (Howard Hinnant's algorithm)
    let z = secs.div_euclid(86400) + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    let mon = match m {
        1 => "Jan",
        2 => "Feb",
        3 => "Mar",
        4 => "Apr",
        5 => "May",
        6 => "Jun",
        7 => "Jul",
        8 => "Aug",
        9 => "Sep",
        10 => "Oct",
        11 => "Nov",
        _ => "Dec",
    };
    format!("{} {:2} {}", mon, d, year)
}

pub fn run(args: &[String]) -> Result<(), String> {
    let opts = match parse_args(args)? {
        Some(o) => o,
        None => return Ok(()),
    };
    let delta = read_delta(Path::new(&opts.delta_path))?;

    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(1 << 20, stdout.lock());
    write_coords(&delta, &opts, &mut out)?;
    out.flush().map_err(|e| e.to_string())
}
