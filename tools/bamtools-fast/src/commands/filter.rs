use crate::bam::{stream_bam_inputs, BamHeader, BamRecord, BamRecordIter, Region};
use crate::bgzf::BgzfStreamWriter;
use crate::commands::{Device, GlobalOpts};
use crate::cuda::CudaCtx;
use crate::simd;
use std::fs::File;
use std::io::{self, BufWriter, Write};

#[derive(Clone, Debug)]
enum IntCmp {
    Eq(i64),
    Ne(i64),
    Gt(i64),
    Ge(i64),
    Lt(i64),
    Le(i64),
}

impl IntCmp {
    fn parse(s: &str) -> Result<Self, String> {
        let t = s.trim();
        if let Some(rest) = t.strip_prefix(">=") {
            Ok(IntCmp::Ge(rest.trim().parse().map_err(|_| format!("invalid int filter: {}", s))?))
        } else if let Some(rest) = t.strip_prefix("<=") {
            Ok(IntCmp::Le(rest.trim().parse().map_err(|_| format!("invalid int filter: {}", s))?))
        } else if let Some(rest) = t.strip_prefix("!=") {
            Ok(IntCmp::Ne(rest.trim().parse().map_err(|_| format!("invalid int filter: {}", s))?))
        } else if let Some(rest) = t.strip_prefix("==") {
            Ok(IntCmp::Eq(rest.trim().parse().map_err(|_| format!("invalid int filter: {}", s))?))
        } else if let Some(rest) = t.strip_prefix('>') {
            Ok(IntCmp::Gt(rest.trim().parse().map_err(|_| format!("invalid int filter: {}", s))?))
        } else if let Some(rest) = t.strip_prefix('<') {
            Ok(IntCmp::Lt(rest.trim().parse().map_err(|_| format!("invalid int filter: {}", s))?))
        } else if let Some(rest) = t.strip_prefix('!') {
            Ok(IntCmp::Ne(rest.trim().parse().map_err(|_| format!("invalid int filter: {}", s))?))
        } else {
            Ok(IntCmp::Eq(t.parse().map_err(|_| format!("invalid int filter: {}", s))?))
        }
    }

    #[inline]
    fn matches(&self, v: i64) -> bool {
        match *self {
            IntCmp::Eq(x) => v == x,
            IntCmp::Ne(x) => v != x,
            IntCmp::Gt(x) => v > x,
            IntCmp::Ge(x) => v >= x,
            IntCmp::Lt(x) => v < x,
            IntCmp::Le(x) => v <= x,
        }
    }
}

fn parse_opt_bool(args: &[String], i: &mut usize) -> bool {
    if let Some(next) = args.get(*i + 1) {
        match next.to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => {
                *i += 1;
                return true;
            }
            "false" | "0" | "no" => {
                *i += 1;
                return false;
            }
            _ => {}
        }
    }
    true
}

fn parse_tag_spec(spec: &str) -> Result<([u8; 2], Option<String>), String> {
    if let Some((k, v)) = spec.split_once(':') {
        let kb = k.as_bytes();
        if kb.len() != 2 {
            return Err(format!("invalid tag name in '{}'", spec));
        }
        Ok(([kb[0], kb[1]], Some(v.to_string())))
    } else {
        let kb = spec.as_bytes();
        if kb.len() != 2 {
            return Err(format!("invalid tag name in '{}'", spec));
        }
        Ok(([kb[0], kb[1]], None))
    }
}

pub fn run(args: &[String], g: &GlobalOpts) -> Result<(), String> {
    let mut in_files = Vec::new();
    let mut list_file = None;
    let mut out_file: Option<&str> = None;
    let mut force_compression = false;
    let mut region: Option<Region> = None;

    let mut req_bits: u16 = 0;
    let mut exc_bits: u16 = 0;
    let mut exact_flag: Option<u16> = None;
    let mut min_mapq: u8 = 0;
    let mut max_mapq: u8 = 255;
    let mut mapq_ne: Option<u8> = None;
    let mut length_cmp: Option<IntCmp> = None;
    let mut isize_cmp: Option<IntCmp> = None;
    let mut name_filter: Option<String> = None;
    let mut tag_filters: Vec<([u8; 2], Option<String>)> = Vec::new();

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
            "-out" => {
                i += 1;
                out_file = Some(args.get(i).ok_or("missing value for -out")?.as_str());
            }
            "-region" => {
                i += 1;
                region = Some(Region::parse(args.get(i).ok_or("missing value for -region")?)?);
            }
            "-forceCompression" => force_compression = true,
            "-alignmentFlag" => {
                i += 1;
                let v: u16 = args.get(i).ok_or("missing value for -alignmentFlag")?.parse().map_err(|_| "invalid -alignmentFlag")?;
                exact_flag = Some(v);
            }
            "-mapQuality" => {
                i += 1;
                let cmp = IntCmp::parse(args.get(i).ok_or("missing value for -mapQuality")?)?;
                match cmp {
                    IntCmp::Ge(x) => min_mapq = min_mapq.max(x.clamp(0, 255) as u8),
                    IntCmp::Gt(x) => min_mapq = min_mapq.max((x + 1).clamp(0, 255) as u8),
                    IntCmp::Le(x) => max_mapq = max_mapq.min(x.clamp(0, 255) as u8),
                    IntCmp::Lt(x) => max_mapq = max_mapq.min((x - 1).clamp(0, 255) as u8),
                    IntCmp::Eq(x) => {
                        let c = x.clamp(0, 255) as u8;
                        min_mapq = min_mapq.max(c);
                        max_mapq = max_mapq.min(c);
                    }
                    IntCmp::Ne(x) => mapq_ne = Some(x.clamp(0, 255) as u8),
                }
            }
            "-length" => {
                i += 1;
                length_cmp = Some(IntCmp::parse(args.get(i).ok_or("missing value for -length")?)?);
            }
            "-insertSize" => {
                i += 1;
                isize_cmp = Some(IntCmp::parse(args.get(i).ok_or("missing value for -insertSize")?)?);
            }
            "-name" => {
                i += 1;
                name_filter = Some(args.get(i).ok_or("missing value for -name")?.clone());
            }
            "-tag" => {
                i += 1;
                tag_filters.push(parse_tag_spec(args.get(i).ok_or("missing value for -tag")?)?);
            }
            "-isMapped" => {
                if parse_opt_bool(args, &mut i) { exc_bits |= 0x0004; } else { req_bits |= 0x0004; }
            }
            "-isMateMapped" => {
                if parse_opt_bool(args, &mut i) { exc_bits |= 0x0008; } else { req_bits |= 0x0008; }
            }
            "-isPaired" => {
                if parse_opt_bool(args, &mut i) { req_bits |= 0x0001; } else { exc_bits |= 0x0001; }
            }
            "-isProperPair" => {
                if parse_opt_bool(args, &mut i) { req_bits |= 0x0002; } else { exc_bits |= 0x0002; }
            }
            "-isReverseStrand" => {
                if parse_opt_bool(args, &mut i) { req_bits |= 0x0010; } else { exc_bits |= 0x0010; }
            }
            "-isMateReverseStrand" => {
                if parse_opt_bool(args, &mut i) { req_bits |= 0x0020; } else { exc_bits |= 0x0020; }
            }
            "-isFirstMate" => {
                if parse_opt_bool(args, &mut i) { req_bits |= 0x0040; } else { exc_bits |= 0x0040; }
            }
            "-isSecondMate" => {
                if parse_opt_bool(args, &mut i) { req_bits |= 0x0080; } else { exc_bits |= 0x0080; }
            }
            "-isPrimaryAlignment" => {
                if parse_opt_bool(args, &mut i) { exc_bits |= 0x0100; } else { req_bits |= 0x0100; }
            }
            "-isFailedQC" => {
                if parse_opt_bool(args, &mut i) { req_bits |= 0x0200; } else { exc_bits |= 0x0200; }
            }
            "-isDuplicate" => {
                if parse_opt_bool(args, &mut i) { req_bits |= 0x0400; } else { exc_bits |= 0x0400; }
            }
            "-isSingleton" => {
                if parse_opt_bool(args, &mut i) {
                    req_bits |= 0x0001 | 0x0008;
                    exc_bits |= 0x0004;
                }
            }
            "-script" => {
                return Err("-script JSON filter files are not yet supported in v0.2.0".to_string());
            }
            other => return Err(format!("unknown filter option: {}", other)),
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

    let mut sw: BgzfStreamWriter<Box<dyn Write>> = match out_file {
        Some(p) => {
            let f = File::create(p).map_err(|e| format!("failed to create {}: {}", p, e))?;
            BgzfStreamWriter::new(Box::new(BufWriter::with_capacity(256 * 1024, f)), true, g.threads)
        }
        None => BgzfStreamWriter::new(Box::new(io::stdout().lock()), force_compression, g.threads),
    };

    const BATCH: usize = 65536;
    let mut flags: Vec<u16> = Vec::with_capacity(BATCH);
    let mut mapqs: Vec<u8> = Vec::with_capacity(BATCH);
    let mut mask: Vec<u8> = Vec::with_capacity(BATCH);
    let mut out_chunk: Vec<u8> = Vec::with_capacity(256 * 1024);

    let process_chunk = |data: &[u8],
                         hdr: &BamHeader,
                         flags: &mut Vec<u16>,
                         mapqs: &mut Vec<u8>,
                         mask: &mut Vec<u8>,
                         out_chunk: &mut Vec<u8>,
                         sw: &mut BgzfStreamWriter<Box<dyn Write>>|
     -> Result<(), String> {
        let recs: Vec<BamRecord<'_>> = BamRecordIter::new(data, 0).collect();
        let n = recs.len();
        if n == 0 {
            return Ok(());
        }
        flags.clear();
        mapqs.clear();
        flags.reserve(n);
        mapqs.reserve(n);
        for rec in &recs {
            flags.push(rec.flag);
            mapqs.push(rec.mapq);
        }
        mask.resize(n, 0);
        let used_gpu = if let Some(ref ctx) = cuda_ctx {
            ctx.filter_batch(flags, mapqs, req_bits, exc_bits, min_mapq, max_mapq, exact_flag, mask)
                .is_ok()
        } else {
            false
        };
        if !used_gpu {
            simd::filter_batch(flags, mapqs, req_bits, exc_bits, min_mapq, max_mapq, exact_flag, mask, g.simd);
        }

        out_chunk.clear();
        for (idx, rec) in recs.iter().enumerate() {
            if mask[idx] == 0 {
                continue;
            }
            if let Some(ne) = mapq_ne {
                if rec.mapq == ne {
                    continue;
                }
            }
            if let Some(ref reg) = region {
                if !reg.matches(hdr, rec) {
                    continue;
                }
            }
            if let Some(ref lc) = length_cmp {
                if !lc.matches(rec.l_seq as i64) {
                    continue;
                }
            }
            if let Some(ref ic) = isize_cmp {
                if !ic.matches(rec.tlen as i64) {
                    continue;
                }
            }
            if let Some(ref nf) = name_filter {
                let rn = rec.read_name_str();
                if let Some(neg) = nf.strip_prefix('!') {
                    if rn == neg {
                        continue;
                    }
                } else if rn != nf.as_str() {
                    continue;
                }
            }
            if !tag_filters.is_empty() {
                let mut ok = true;
                for (tag, val_opt) in &tag_filters {
                    match rec.find_tag(*tag) {
                        None => {
                            ok = false;
                            break;
                        }
                        Some(av) => {
                            if let Some(expected) = val_opt {
                                if av.as_string() != *expected {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                    }
                }
                if !ok {
                    continue;
                }
            }
            out_chunk.extend_from_slice(rec.raw);
        }
        if !out_chunk.is_empty() {
            sw.write_all(out_chunk)?;
        }
        Ok(())
    };

    let mut wrote_header = false;
    stream_bam_inputs(
        &in_files,
        list_file,
        g.threads,
        |_bi, _hdr| Ok(()),
        |bi, hdr, data| {
            if bi == 0 && !wrote_header {
                wrote_header = true;
                sw.write_all(&hdr.serialize())?;
            }
            process_chunk(data, hdr, &mut flags, &mut mapqs, &mut mask, &mut out_chunk, &mut sw)
        },
    )?;

    sw.finish()
}
