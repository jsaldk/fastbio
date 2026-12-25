use std::io::{self, Write};

use rayon::prelude::*;

use crate::io::{
    default_threads, format_score, index_chroms, lookup_chrom_slice, unescape_delim, BedError,
    BedRec, BedStream, InputData, OutBuf,
};

fn print_help() {
    println!(
        "bedmap (bedops-fast {})\n\
         \n\
         Usage:\n\
         \x20 bedmap [process-flags] [overlap-option] <operations...> <ref.bed> [map.bed]\n\
         \n\
         Process Flags:\n\
         \x20 --chrom <chr>        Process only the specified chromosome\n\
         \x20 --delim <str>        Output column delimiter (default '|')\n\
         \x20 --multidelim <str>   Multi-value delimiter (default ';')\n\
         \x20 --prec <int>         Decimal places for floating-point outputs (default 6)\n\
         \x20 --sci                Format floating-point outputs in scientific notation\n\
         \x20 --skip-unmapped      Omit reference rows with zero overlapping map rows\n\
         \x20 --ec                 Strictly validate input sorting and coordinates\n\
         \x20 --header             Skip header lines\n\
         \x20 --faster             Enable fast sweep mode (compatible overlap predicates)\n\
         \x20 --sweep-all          Scan map input fully even after reference finishes\n\
         \x20 --help               Show this help message\n\
         \x20 --version            Show version information\n\
         \n\
         Overlap Options:\n\
         \x20 --bp-ovr <int>       Minimum overlap bases (default 1)\n\
         \x20 --range <int>        Match map elements within <int> bp of ref element\n\
         \x20 --fraction-ref <f>   Minimum overlapped fraction of ref length\n\
         \x20 --fraction-map <f>   Minimum overlapped fraction of map length\n\
         \x20 --fraction-both <f>  Both ref and map fractions must meet <f>\n\
         \x20 --fraction-either <f> Either ref or map fraction must meet <f>\n\
         \x20 --exact              Require identical start and end coordinates\n\
         \n\
         Operations:\n\
         \x20 --count, --bases, --bases-uniq, --bases-uniq-f, --indicator,\n\
         \x20 --echo, --echo-ref-name, --echo-ref-size, --echo-map, --echo-map-id,\n\
         \x20 --echo-map-id-uniq, --echo-map-range, --echo-map-score, --echo-map-size,\n\
         \x20 --echo-overlap-size, --sum, --mean, --median, --min, --max,\n\
         \x20 --min-element, --max-element, --stdev, --variance, --cv,\n\
         \x20 --mad [mult], --kth <p>, --tmean <low> <hi>",
        crate::VERSION
    );
}

#[derive(Clone, Copy)]
enum OverlapMode {
    BpOvr(u64),
    Range(u64),
    FractionRef(f64),
    FractionMap(f64),
    FractionBoth(f64),
    FractionEither(f64),
    Exact,
}

#[derive(Clone, Copy)]
enum MapOp {
    Count,
    Bases,
    BasesUniq,
    BasesUniqF,
    Indicator,
    Echo,
    EchoRefName,
    EchoRefSize,
    EchoMap,
    EchoMapId,
    EchoMapIdUniq,
    EchoMapRange,
    EchoMapScore,
    EchoMapSize,
    EchoOverlapSize,
    Sum,
    Mean,
    Median,
    Min,
    Max,
    MinElement,
    MaxElement,
    Stdev,
    Variance,
    Cv,
    Mad(f64),
    Kth(f64),
    Tmean(f64, f64),
}

impl MapOp {
    fn needs_score(&self) -> bool {
        matches!(
            self,
            MapOp::EchoMapScore
                | MapOp::Sum
                | MapOp::Mean
                | MapOp::Median
                | MapOp::Min
                | MapOp::Max
                | MapOp::MinElement
                | MapOp::MaxElement
                | MapOp::Stdev
                | MapOp::Variance
                | MapOp::Cv
                | MapOp::Mad(_)
                | MapOp::Kth(_)
                | MapOp::Tmean(_, _)
        )
    }

    fn needs_id(&self) -> bool {
        matches!(self, MapOp::EchoMapId | MapOp::EchoMapIdUniq)
    }
}

#[derive(Clone, Copy)]
struct MapElem<'a> {
    start: u64,
    end: u64,
    line: &'a [u8],
    col5_range: Option<(usize, usize)>,
    id: Option<&'a [u8]>,
    score: f64,
}

#[inline]
fn qualifies(mode: OverlapMode, rs: u64, re: u64, ms: u64, me: u64) -> (bool, u64) {
    match mode {
        OverlapMode::Range(r) => {
            if ms < re.saturating_add(r) && me.saturating_add(r) > rs {
                let ov = re.min(me).saturating_sub(rs.max(ms));
                (true, ov)
            } else {
                (false, 0)
            }
        }
        OverlapMode::BpOvr(bp) => {
            let ov = re.min(me).saturating_sub(rs.max(ms));
            (ov >= bp, ov)
        }
        OverlapMode::Exact => {
            if rs == ms && re == me {
                (true, re - rs)
            } else {
                (false, 0)
            }
        }
        OverlapMode::FractionRef(f) => {
            let ov = re.min(me).saturating_sub(rs.max(ms));
            if ov == 0 {
                return (false, 0);
            }
            let ok = (ov as f64) / ((re - rs) as f64) >= f;
            (ok, ov)
        }
        OverlapMode::FractionMap(f) => {
            let ov = re.min(me).saturating_sub(rs.max(ms));
            if ov == 0 {
                return (false, 0);
            }
            let ok = (ov as f64) / ((me - ms) as f64) >= f;
            (ok, ov)
        }
        OverlapMode::FractionBoth(f) => {
            let ov = re.min(me).saturating_sub(rs.max(ms));
            if ov == 0 {
                return (false, 0);
            }
            let ok = (ov as f64) / ((re - rs) as f64) >= f
                && (ov as f64) / ((me - ms) as f64) >= f;
            (ok, ov)
        }
        OverlapMode::FractionEither(f) => {
            let ov = re.min(me).saturating_sub(rs.max(ms));
            if ov == 0 {
                return (false, 0);
            }
            let ok = (ov as f64) / ((re - rs) as f64) >= f
                || (ov as f64) / ((me - ms) as f64) >= f;
            (ok, ov)
        }
    }
}

fn write_map_elem_line(
    out: &mut OutBuf<'_>,
    elem: &MapElem<'_>,
    reformat_score: bool,
    prec: usize,
    sci: bool,
    fbuf: &mut Vec<u8>,
) {
    if reformat_score {
        if let Some((s5, e5)) = elem.col5_range {
            out.push_bytes(&elem.line[..s5]);
            fbuf.clear();
            format_score(fbuf, elem.score, prec, sci);
            out.push_bytes(fbuf);
            out.push_bytes(&elem.line[e5..]);
            return;
        }
    }
    out.push_bytes(elem.line);
}

fn write_ref_echo(
    out: &mut OutBuf<'_>,
    rec: &BedRec<'_>,
    self_map_reformat: bool,
    prec: usize,
    sci: bool,
    fbuf: &mut Vec<u8>,
) -> Result<(), BedError> {
    if self_map_reformat {
        if let Some((s5, e5)) = rec.col5_range() {
            let val: f64 = fast_float2::parse(&rec.line[s5..e5]).map_err(|_| {
                BedError::Parse("invalid floating-point score in column 5".into())
            })?;
            out.push_bytes(&rec.line[..s5]);
            fbuf.clear();
            format_score(fbuf, val, prec, sci);
            out.push_bytes(fbuf);
            out.push_bytes(&rec.line[e5..]);
            return Ok(());
        }
    }
    out.push_bytes(rec.line);
    Ok(())
}

fn median_sorted(a: &[f64]) -> f64 {
    let n = a.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 {
        a[n / 2]
    } else {
        0.5 * (a[n / 2 - 1] + a[n / 2])
    }
}

fn kth_sorted(a: &[f64], p: f64) -> f64 {
    let n = a.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return a[0];
    }
    if p <= 0.0 {
        return a[0];
    }
    if p >= 1.0 {
        return a[n - 1];
    }
    let pn = p * (n as f64);
    let idx = pn.floor() as usize;
    if idx == 0 {
        0.5 * (a[0] + a[1])
    } else if (pn - (idx as f64)).abs() < 1e-12 && idx < n {
        0.5 * (a[idx - 1] + a[idx])
    } else {
        a[idx.min(n - 1)]
    }
}

fn tmean_sorted(a: &[f64], low: f64, hi: f64) -> f64 {
    let n = a.len();
    if n == 0 {
        return f64::NAN;
    }
    let mut start = (low * (n as f64) + 0.5).floor() as usize;
    let drop_hi = (hi * (n as f64) + 0.5).floor() as usize;
    let mut end = n.saturating_sub(drop_hi);
    if start >= end {
        if end > 0 {
            start = end - 1;
        } else {
            start = 0;
            end = 1;
        }
    }
    let sum: f64 = a[start..end].iter().sum();
    sum / ((end - start) as f64)
}

fn parse_map_elem<'a>(
    rec: BedRec<'a>,
    need_score: bool,
    need_id: bool,
    path: &str,
) -> Result<MapElem<'a>, BedError> {
    let id = if need_id {
        Some(rec.col4().ok_or_else(|| {
            BedError::Parse(format!("in {path}: expected at least 4 columns for ID operation"))
        })?)
    } else {
        None
    };
    let (col5_range, score) = if need_score {
        let range = rec.col5_range().ok_or_else(|| {
            BedError::Parse(format!("in {path}: expected at least 5 columns for score operation"))
        })?;
        let val: f64 = fast_float2::parse(&rec.line[range.0..range.1]).map_err(|_| {
            BedError::Parse(format!("in {path}: invalid numeric score in column 5"))
        })?;
        (Some(range), val)
    } else {
        (None, 0.0)
    };
    Ok(MapElem {
        start: rec.start,
        end: rec.end,
        line: rec.line,
        col5_range,
        id,
        score,
    })
}

pub fn run(args: &[String]) -> Result<(), BedError> {
    let mut chrom: Option<Vec<u8>> = None;
    let mut delim = b"|".to_vec();
    let mut multidelim = b";".to_vec();
    let mut prec: usize = 6;
    let mut sci = false;
    let mut skip_unmapped = false;
    let mut ec = false;
    let mut header = false;
    let mut _faster = false;
    let mut sweep_all = false;
    let mut overlap: Option<OverlapMode> = None;
    let mut ops: Vec<MapOp> = Vec::new();
    let mut files: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                print_help();
                return Ok(());
            }
            "--version" | "-V" => {
                println!("bedmap (bedops-fast {})", crate::VERSION);
                return Ok(());
            }
            "--chrom" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| BedError::Usage("--chrom requires a chromosome name".into()))?;
                chrom = Some(v.as_bytes().to_vec());
            }
            "--delim" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| BedError::Usage("--delim requires a value".into()))?;
                delim = unescape_delim(v);
            }
            "--multidelim" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| BedError::Usage("--multidelim requires a value".into()))?;
                multidelim = unescape_delim(v);
            }
            "--prec" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| BedError::Usage("--prec requires a non-negative integer".into()))?;
                prec = v
                    .parse()
                    .map_err(|_| BedError::Usage(format!("invalid --prec '{v}'")))?;
            }
            "--sci" => sci = true,
            "--skip-unmapped" => skip_unmapped = true,
            "--ec" => ec = true,
            "--header" => header = true,
            "--faster" => _faster = true,
            "--sweep-all" => sweep_all = true,
            "--bp-ovr" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| BedError::Usage("--bp-ovr requires an integer".into()))?;
                let n: u64 = v
                    .parse()
                    .map_err(|_| BedError::Usage(format!("invalid --bp-ovr '{v}'")))?;
                set_overlap(&mut overlap, OverlapMode::BpOvr(n))?;
            }
            "--range" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| BedError::Usage("--range requires a non-negative integer".into()))?;
                let n: u64 = v
                    .parse()
                    .map_err(|_| BedError::Usage(format!("invalid --range '{v}'")))?;
                let mode = if n == 0 {
                    OverlapMode::BpOvr(1)
                } else {
                    OverlapMode::Range(n)
                };
                set_overlap(&mut overlap, mode)?;
            }
            "--fraction-ref" => {
                i += 1;
                let v = parse_unit_frac(args.get(i), "--fraction-ref")?;
                set_overlap(&mut overlap, OverlapMode::FractionRef(v))?;
            }
            "--fraction-map" => {
                i += 1;
                let v = parse_unit_frac(args.get(i), "--fraction-map")?;
                set_overlap(&mut overlap, OverlapMode::FractionMap(v))?;
            }
            "--fraction-both" => {
                i += 1;
                let v = parse_unit_frac(args.get(i), "--fraction-both")?;
                set_overlap(&mut overlap, OverlapMode::FractionBoth(v))?;
            }
            "--fraction-either" => {
                i += 1;
                let v = parse_unit_frac(args.get(i), "--fraction-either")?;
                set_overlap(&mut overlap, OverlapMode::FractionEither(v))?;
            }
            "--exact" => set_overlap(&mut overlap, OverlapMode::Exact)?,
            "--count" => ops.push(MapOp::Count),
            "--bases" => ops.push(MapOp::Bases),
            "--bases-uniq" => ops.push(MapOp::BasesUniq),
            "--bases-uniq-f" => ops.push(MapOp::BasesUniqF),
            "--indicator" => ops.push(MapOp::Indicator),
            "--echo" => ops.push(MapOp::Echo),
            "--echo-ref-name" => ops.push(MapOp::EchoRefName),
            "--echo-ref-size" => ops.push(MapOp::EchoRefSize),
            "--echo-map" => ops.push(MapOp::EchoMap),
            "--echo-map-id" => ops.push(MapOp::EchoMapId),
            "--echo-map-id-uniq" => ops.push(MapOp::EchoMapIdUniq),
            "--echo-map-range" => ops.push(MapOp::EchoMapRange),
            "--echo-map-score" => ops.push(MapOp::EchoMapScore),
            "--echo-map-size" => ops.push(MapOp::EchoMapSize),
            "--echo-overlap-size" => ops.push(MapOp::EchoOverlapSize),
            "--sum" => ops.push(MapOp::Sum),
            "--mean" => ops.push(MapOp::Mean),
            "--median" => ops.push(MapOp::Median),
            "--min" => ops.push(MapOp::Min),
            "--max" => ops.push(MapOp::Max),
            "--min-element" => ops.push(MapOp::MinElement),
            "--max-element" => ops.push(MapOp::MaxElement),
            "--stdev" => ops.push(MapOp::Stdev),
            "--variance" => ops.push(MapOp::Variance),
            "--cv" => ops.push(MapOp::Cv),
            "--mad" => {
                let mut mult = 1.0f64;
                if let Some(next) = args.get(i + 1) {
                    if !next.starts_with('-') && !std::path::Path::new(next).exists() {
                        if let Ok(m) = next.parse::<f64>() {
                            if m > 0.0 && m.is_finite() {
                                mult = m;
                                i += 1;
                            }
                        }
                    }
                }
                ops.push(MapOp::Mad(mult));
            }
            "--kth" => {
                i += 1;
                let v = parse_kth_frac(args.get(i))?;
                ops.push(MapOp::Kth(v));
            }
            "--tmean" => {
                i += 1;
                let lo: f64 = args
                    .get(i)
                    .ok_or_else(|| BedError::Usage("--tmean requires <low> <hi>".into()))?
                    .parse()
                    .map_err(|_| BedError::Usage("invalid --tmean <low>".into()))?;
                i += 1;
                let hi: f64 = args
                    .get(i)
                    .ok_or_else(|| BedError::Usage("--tmean requires <low> <hi>".into()))?
                    .parse()
                    .map_err(|_| BedError::Usage("invalid --tmean <hi>".into()))?;
                if lo < 0.0 || hi < 0.0 || lo + hi > 1.0 {
                    return Err(BedError::Usage("invalid --tmean bounds".into()));
                }
                ops.push(MapOp::Tmean(lo, hi));
            }
            "-" => files.push("-".into()),
            s if s.starts_with("--") => {
                return Err(BedError::Usage(format!("unknown option '{s}' for bedmap")));
            }
            _ => files.push(args[i].clone()),
        }
        i += 1;
    }

    if ops.is_empty() {
        return Err(BedError::Usage("bedmap requires at least one operation".into()));
    }
    if files.is_empty() || files.len() > 2 {
        return Err(BedError::Usage(
            "bedmap requires 1 or 2 input files: <ref.bed> [map.bed]".into(),
        ));
    }

    let overlap_mode = overlap.unwrap_or(OverlapMode::BpOvr(1));
    let range_pad: u64 = match overlap_mode {
        OverlapMode::Range(r) => r,
        _ => 0,
    };
    let need_score = ops.iter().any(|o| o.needs_score());
    let need_id = ops.iter().any(|o| o.needs_id());
    let need_sorted_scores = ops.iter().any(|o| {
        matches!(
            o,
            MapOp::Median | MapOp::Mad(_) | MapOp::Kth(_) | MapOp::Tmean(_, _)
        )
    });
    let need_variance = ops
        .iter()
        .any(|o| matches!(o, MapOp::Variance | MapOp::Stdev | MapOp::Cv));
    let need_bases_uniq = ops
        .iter()
        .any(|o| matches!(o, MapOp::BasesUniq | MapOp::BasesUniqF));

    let self_map = files.len() == 1;
    let r_data = InputData::open(&files[0])?;
    let m_data = if self_map {
        None
    } else {
        Some(InputData::open(&files[1])?)
    };
    let m_bytes = match &m_data {
        Some(d) => d.as_bytes(),
        None => r_data.as_bytes(),
    };
    let m_path = if self_map { &files[0] } else { &files[1] };

    let cfg = MapConfig {
        ops,
        overlap_mode,
        range_pad,
        need_score,
        need_id,
        need_sorted_scores,
        need_variance,
        need_bases_uniq,
        delim,
        multidelim,
        prec,
        sci,
        skip_unmapped,
        self_map,
        ec,
        sweep_all,
        ref_path: files[0].clone(),
        map_path: m_path.to_string(),
    };

    let r_bytes = r_data.as_bytes();
    let threads = default_threads();
    let can_parallel = !cfg.ec
        && chrom.is_none()
        && threads > 1
        && (r_bytes.len() + m_bytes.len()) >= 512 * 1024;

    if can_parallel {
        let r_idx = index_chroms(r_bytes, header);
        if r_idx.len() >= 2 {
            let m_idx = if self_map {
                r_idx.clone()
            } else {
                index_chroms(m_bytes, header)
            };
            let n_threads = threads.min(r_idx.len());
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n_threads)
                .build()
                .map_err(|e| BedError::Io(format!("failed to create thread pool: {e}")))?;

            let stdout = io::stdout();
            let mut lock = stdout.lock();

            for wave in r_idx.chunks(n_threads) {
                let bufs: Vec<Vec<u8>> = pool.install(|| {
                    wave.par_iter()
                        .map(|&(ch, rs, re)| {
                            let (ms, me) = lookup_chrom_slice(&m_idx, ch);
                            let mut r_stream =
                                BedStream::from_range(r_bytes, rs, re, &cfg.ref_path, header);
                            let mut m_stream =
                                BedStream::from_range(m_bytes, ms, me, &cfg.map_path, header);
                            let has_echo = cfg.ops.iter().any(|o| {
                                matches!(
                                    o,
                                    MapOp::Echo
                                        | MapOp::EchoMap
                                        | MapOp::MinElement
                                        | MapOp::MaxElement
                                )
                            });
                            let cap = if has_echo {
                                (re - rs).saturating_mul(2)
                            } else {
                                re - rs
                            };
                            let mut out_vec = Vec::with_capacity(cap);
                            let mut out = OutBuf::from_vec(&mut out_vec);
                            sweep_bedmap(&mut r_stream, &mut m_stream, &cfg, &mut out)?;
                            drop(out);
                            Ok(out_vec)
                        })
                        .collect::<Result<Vec<_>, BedError>>()
                })?;
                for b in bufs {
                    if !b.is_empty() {
                        lock.write_all(&b)?;
                    }
                }
            }
            lock.flush()?;
            return Ok(());
        }
    }

    let mut r_stream = BedStream::new(r_bytes, &cfg.ref_path, header, ec, chrom.as_deref());
    let mut m_stream = BedStream::new(m_bytes, &cfg.map_path, header, ec, chrom.as_deref());
    let stdout = io::stdout();
    let mut out = OutBuf::new(stdout.lock());
    sweep_bedmap(&mut r_stream, &mut m_stream, &cfg, &mut out)?;
    out.flush()
}

struct MapConfig {
    ops: Vec<MapOp>,
    overlap_mode: OverlapMode,
    range_pad: u64,
    need_score: bool,
    need_id: bool,
    need_sorted_scores: bool,
    need_variance: bool,
    need_bases_uniq: bool,
    delim: Vec<u8>,
    multidelim: Vec<u8>,
    prec: usize,
    sci: bool,
    skip_unmapped: bool,
    self_map: bool,
    ec: bool,
    sweep_all: bool,
    ref_path: String,
    map_path: String,
}

fn sweep_bedmap<'a>(
    r_stream: &mut BedStream<'a>,
    m_stream: &mut BedStream<'a>,
    cfg: &MapConfig,
    out: &mut OutBuf<'_>,
) -> Result<(), BedError> {
    let mut cur_chrom: Option<&[u8]> = None;
    let mut active: Vec<MapElem<'_>> = Vec::with_capacity(64);
    let mut m_peek: Option<BedRec<'_>> = m_stream.next_rec()?;

    let mut hits: Vec<(usize, u64)> = Vec::with_capacity(64);
    let mut scores: Vec<f64> = Vec::with_capacity(64);
    let mut devs: Vec<f64> = Vec::with_capacity(64);
    let mut id_scratch: Vec<&[u8]> = Vec::with_capacity(64);
    let mut fbuf: Vec<u8> = Vec::with_capacity(64);

    while let Some(r) = r_stream.next_rec()? {
        if cur_chrom != Some(r.chrom) {
            cur_chrom = Some(r.chrom);
            active.clear();
            while let Some(m) = m_peek {
                if m.chrom < r.chrom {
                    m_peek = m_stream.next_rec()?;
                } else {
                    break;
                }
            }
        }

        let mut w = 0usize;
        for idx in 0..active.len() {
            if active[idx].end.saturating_add(cfg.range_pad) > r.start {
                active[w] = active[idx];
                w += 1;
            }
        }
        active.truncate(w);

        let pull_limit = r.end.saturating_add(cfg.range_pad);
        while let Some(m) = m_peek {
            if m.chrom != r.chrom || m.start >= pull_limit {
                break;
            }
            if m.end.saturating_add(cfg.range_pad) > r.start {
                active.push(parse_map_elem(m, cfg.need_score, cfg.need_id, &cfg.map_path)?);
            }
            m_peek = m_stream.next_rec()?;
        }

        hits.clear();
        let mut total_ov_bp: u64 = 0;
        let mut sum_score: f64 = 0.0;
        let mut min_score: f64 = f64::INFINITY;
        let mut max_score: f64 = f64::NEG_INFINITY;
        let mut min_elem_idx: usize = 0;
        let mut max_elem_idx: usize = 0;

        for (idx, me) in active.iter().enumerate() {
            let (ok, ov) = qualifies(cfg.overlap_mode, r.start, r.end, me.start, me.end);
            if ok {
                hits.push((idx, ov));
                total_ov_bp += ov;
                if cfg.need_score {
                    let sc = me.score;
                    sum_score += sc;
                    if hits.len() == 1 || sc < min_score {
                        min_score = sc;
                        min_elem_idx = idx;
                    }
                    if hits.len() == 1 || sc > max_score {
                        max_score = sc;
                        max_elem_idx = idx;
                    }
                }
            }
        }

        let n = hits.len();
        if cfg.skip_unmapped && n == 0 {
            continue;
        }

        let bases_uniq: u64 = if cfg.need_bases_uniq && n > 0 {
            let mut u_bp: u64 = 0;
            let mut cur_s: u64 = 0;
            let mut cur_e: u64 = 0;
            let mut has_cur = false;
            for &(idx, _) in &hits {
                let me = &active[idx];
                let s = me.start.max(r.start);
                let e = me.end.min(r.end);
                if s >= e {
                    continue;
                }
                if !has_cur {
                    cur_s = s;
                    cur_e = e;
                    has_cur = true;
                } else if s <= cur_e {
                    if e > cur_e {
                        cur_e = e;
                    }
                } else {
                    u_bp += cur_e - cur_s;
                    cur_s = s;
                    cur_e = e;
                }
            }
            if has_cur {
                u_bp += cur_e - cur_s;
            }
            u_bp
        } else {
            0
        };

        let mean_val = if n > 0 { sum_score / (n as f64) } else { f64::NAN };
        let var_val = if cfg.need_variance {
            if n < 2 {
                f64::NAN
            } else {
                let mut sq = 0.0f64;
                for &(idx, _) in &hits {
                    let d = active[idx].score - mean_val;
                    sq += d * d;
                }
                sq / ((n - 1) as f64)
            }
        } else {
            f64::NAN
        };

        if cfg.need_sorted_scores {
            scores.clear();
            for &(idx, _) in &hits {
                scores.push(active[idx].score);
            }
            scores.sort_unstable_by(|a, b| a.total_cmp(b));
        }

        for (oi, &op) in cfg.ops.iter().enumerate() {
            if oi > 0 {
                out.push_bytes(&cfg.delim);
            }
            match op {
                MapOp::Count => out.push_u64(n as u64),
                MapOp::Bases => out.push_u64(total_ov_bp),
                MapOp::BasesUniq => out.push_u64(bases_uniq),
                MapOp::BasesUniqF => {
                    let frac = (bases_uniq as f64) / ((r.end - r.start) as f64);
                    fbuf.clear();
                    format_score(&mut fbuf, frac, cfg.prec, cfg.sci);
                    out.push_bytes(&fbuf);
                }
                MapOp::Indicator => out.push_byte(if n > 0 { b'1' } else { b'0' }),
                MapOp::Echo => {
                    write_ref_echo(
                        out,
                        &r,
                        cfg.self_map && cfg.need_score,
                        cfg.prec,
                        false,
                        &mut fbuf,
                    )?;
                }
                MapOp::EchoRefName => {
                    let id = r.col4().ok_or_else(|| {
                        BedError::Parse(format!(
                            "in {}: expected at least 4 columns for --echo-ref-name",
                            cfg.ref_path
                        ))
                    })?;
                    out.push_bytes(id);
                }
                MapOp::EchoRefSize => out.push_u64(r.end - r.start),
                MapOp::EchoMap => {
                    for (hi, &(idx, _)) in hits.iter().enumerate() {
                        if hi > 0 {
                            out.push_bytes(&cfg.multidelim);
                        }
                        write_map_elem_line(
                            out,
                            &active[idx],
                            cfg.need_score,
                            cfg.prec,
                            false,
                            &mut fbuf,
                        );
                    }
                }
                MapOp::EchoMapId => {
                    for (hi, &(idx, _)) in hits.iter().enumerate() {
                        if hi > 0 {
                            out.push_bytes(&cfg.multidelim);
                        }
                        out.push_bytes(active[idx].id.unwrap());
                    }
                }
                MapOp::EchoMapIdUniq => {
                    id_scratch.clear();
                    for &(idx, _) in &hits {
                        id_scratch.push(active[idx].id.unwrap());
                    }
                    id_scratch.sort_unstable();
                    id_scratch.dedup();
                    for (hi, id) in id_scratch.iter().enumerate() {
                        if hi > 0 {
                            out.push_bytes(&cfg.multidelim);
                        }
                        out.push_bytes(id);
                    }
                }
                MapOp::EchoMapRange => {
                    if n > 0 {
                        let min_s = active[hits[0].0].start;
                        let mut max_e = 0u64;
                        for &(idx, _) in &hits {
                            if active[idx].end > max_e {
                                max_e = active[idx].end;
                            }
                        }
                        out.push_bytes(r.chrom);
                        out.push_byte(b'\t');
                        out.push_u64(min_s);
                        out.push_byte(b'\t');
                        out.push_u64(max_e);
                    }
                }
                MapOp::EchoMapScore => {
                    for (hi, &(idx, _)) in hits.iter().enumerate() {
                        if hi > 0 {
                            out.push_bytes(&cfg.multidelim);
                        }
                        fbuf.clear();
                        format_score(&mut fbuf, active[idx].score, cfg.prec, cfg.sci);
                        out.push_bytes(&fbuf);
                    }
                }
                MapOp::EchoMapSize => {
                    for (hi, &(idx, _)) in hits.iter().enumerate() {
                        if hi > 0 {
                            out.push_bytes(&cfg.multidelim);
                        }
                        out.push_u64(active[idx].end - active[idx].start);
                    }
                }
                MapOp::EchoOverlapSize => {
                    for (hi, &(_, ov)) in hits.iter().enumerate() {
                        if hi > 0 {
                            out.push_bytes(&cfg.multidelim);
                        }
                        out.push_u64(ov);
                    }
                }
                MapOp::Sum => {
                    fbuf.clear();
                    format_score(
                        &mut fbuf,
                        if n > 0 { sum_score } else { f64::NAN },
                        cfg.prec,
                        cfg.sci,
                    );
                    out.push_bytes(&fbuf);
                }
                MapOp::Mean => {
                    fbuf.clear();
                    format_score(&mut fbuf, mean_val, cfg.prec, cfg.sci);
                    out.push_bytes(&fbuf);
                }
                MapOp::Median => {
                    fbuf.clear();
                    format_score(&mut fbuf, median_sorted(&scores), cfg.prec, cfg.sci);
                    out.push_bytes(&fbuf);
                }
                MapOp::Min => {
                    fbuf.clear();
                    format_score(
                        &mut fbuf,
                        if n > 0 { min_score } else { f64::NAN },
                        cfg.prec,
                        cfg.sci,
                    );
                    out.push_bytes(&fbuf);
                }
                MapOp::Max => {
                    fbuf.clear();
                    format_score(
                        &mut fbuf,
                        if n > 0 { max_score } else { f64::NAN },
                        cfg.prec,
                        cfg.sci,
                    );
                    out.push_bytes(&fbuf);
                }
                MapOp::MinElement => {
                    if n > 0 {
                        write_map_elem_line(
                            out,
                            &active[min_elem_idx],
                            cfg.need_score,
                            cfg.prec,
                            false,
                            &mut fbuf,
                        );
                    } else {
                        out.push_bytes(b"NAN");
                    }
                }
                MapOp::MaxElement => {
                    if n > 0 {
                        write_map_elem_line(
                            out,
                            &active[max_elem_idx],
                            cfg.need_score,
                            cfg.prec,
                            false,
                            &mut fbuf,
                        );
                    } else {
                        out.push_bytes(b"NAN");
                    }
                }
                MapOp::Variance => {
                    fbuf.clear();
                    format_score(&mut fbuf, var_val, cfg.prec, cfg.sci);
                    out.push_bytes(&fbuf);
                }
                MapOp::Stdev => {
                    fbuf.clear();
                    format_score(&mut fbuf, var_val.sqrt(), cfg.prec, cfg.sci);
                    out.push_bytes(&fbuf);
                }
                MapOp::Cv => {
                    let cv = if n < 2 || mean_val == 0.0 {
                        f64::NAN
                    } else {
                        var_val.sqrt() / mean_val
                    };
                    fbuf.clear();
                    format_score(&mut fbuf, cv, cfg.prec, cfg.sci);
                    out.push_bytes(&fbuf);
                }
                MapOp::Mad(mult) => {
                    let val = if n < 2 {
                        f64::NAN
                    } else {
                        let med = median_sorted(&scores);
                        devs.clear();
                        for &s in &scores {
                            devs.push((s - med).abs());
                        }
                        devs.sort_unstable_by(|a, b| a.total_cmp(b));
                        median_sorted(&devs) * mult
                    };
                    fbuf.clear();
                    format_score(&mut fbuf, val, cfg.prec, cfg.sci);
                    out.push_bytes(&fbuf);
                }
                MapOp::Kth(p) => {
                    fbuf.clear();
                    format_score(&mut fbuf, kth_sorted(&scores, p), cfg.prec, cfg.sci);
                    out.push_bytes(&fbuf);
                }
                MapOp::Tmean(lo, hi) => {
                    fbuf.clear();
                    format_score(&mut fbuf, tmean_sorted(&scores, lo, hi), cfg.prec, cfg.sci);
                    out.push_bytes(&fbuf);
                }
            }
        }
        out.push_byte(b'\n');
        out.maybe_flush()?;
    }

    if cfg.sweep_all || cfg.ec {
        while m_stream.next_rec()?.is_some() {}
    }

    Ok(())
}

fn set_overlap(slot: &mut Option<OverlapMode>, mode: OverlapMode) -> Result<(), BedError> {
    if slot.is_some() {
        return Err(BedError::Usage(
            "at most one overlap option may be specified for bedmap".into(),
        ));
    }
    *slot = Some(mode);
    Ok(())
}

fn parse_unit_frac(arg: Option<&String>, flag: &str) -> Result<f64, BedError> {
    let s = arg.ok_or_else(|| BedError::Usage(format!("{flag} requires a value in (0, 1]")))?;
    let v: f64 = s
        .parse()
        .map_err(|_| BedError::Usage(format!("invalid value '{s}' for {flag}")))?;
    if !v.is_finite() || v <= 0.0 || v > 1.0 {
        return Err(BedError::Usage(format!("{flag} expects 0 < val <= 1")));
    }
    Ok(v)
}

fn parse_kth_frac(arg: Option<&String>) -> Result<f64, BedError> {
    let s = arg.ok_or_else(|| BedError::Usage("--kth requires a value in [0, 1]".into()))?;
    let v: f64 = s
        .parse()
        .map_err(|_| BedError::Usage(format!("invalid value '{s}' for --kth")))?;
    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
        return Err(BedError::Usage("--kth expects 0 <= val <= 1".into()));
    }
    Ok(v)
}
