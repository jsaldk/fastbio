use crate::cli::{parse_args, ArgKind, FlagSpec};
use crate::fastx::{for_each_record, for_each_record_in_chunk, write_record};
use crate::io::{open_input, OutputWriter};
use crate::pipeline::run_parallel_files;
use crate::seq_util::{parse_region_str, resolve_region, IdParser};
use crate::simd::{revcomp_inplace, reverse_inplace};
use rustc_hash::{FxHashMap, FxHashSet};
use std::io::{BufRead, BufReader};

pub fn help_text() -> &'static str {
    "Extract subsequences by coordinate region, BED file, or GTF file.\n\n\
Usage:\n  seqkit-fast subseq [flags] [files...]\n\n\
Flags:\n\
  -r, --region string     1-based start:end region (supports negative indices)\n\
  -R, --region-coord      append coordinates to header ID when using -r\n\
      --bed string        BED file of intervals\n\
      --gtf string        GTF file of intervals\n\
      --gtf-tag string    GTF attribute tag for comment (default \"gene_id\")\n\
      --feature strings   restrict GTF feature types\n\
      --chr strings       restrict sequence IDs for --bed / --gtf\n\
  -u, --up-stream int     upstream flanking length\n\
  -d, --down-stream int   downstream flanking length\n\
  -f, --only-flank        output flanking region only\n\
  -U, --update-faidx      compatibility flag\n\
  -h, --help              show help\n"
}

#[derive(Clone)]
struct IntervalFeat {
    chr: Vec<u8>,
    start1: usize, // 1-based inclusive
    end1: usize,   // 1-based inclusive
    strand: char,  // '+' or '-'
    name: String,
}

fn parse_bed(path: &str, chr_filter: &Option<FxHashSet<String>>) -> Result<Vec<IntervalFeat>, String> {
    let reader = open_input(path)?;
    let mut feats = Vec::new();
    for line in BufReader::new(reader).lines() {
        let line = line.map_err(|e| format!("reading BED {}: {}", path, e))?;
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') || t.starts_with("track") || t.starts_with("browser") {
            continue;
        }
        let cols: Vec<&str> = t.split('\t').collect();
        if cols.len() < 3 {
            continue;
        }
        let chr = cols[0];
        if let Some(ref cf) = chr_filter {
            if !cf.contains(&chr.to_lowercase()) {
                continue;
            }
        }
        let s0: usize = cols[1]
            .parse()
            .map_err(|_| format!("invalid BED start: {}", cols[1]))?;
        let e1: usize = cols[2]
            .parse()
            .map_err(|_| format!("invalid BED end: {}", cols[2]))?;
        let name = if cols.len() >= 4 { cols[3].to_string() } else { String::new() };
        let strand = if cols.len() >= 6 && cols[5] == "-" { '-' } else { '+' };
        feats.push(IntervalFeat {
            chr: chr.as_bytes().to_vec(),
            start1: s0 + 1,
            end1: e1,
            strand,
            name,
        });
    }
    Ok(feats)
}

fn extract_gtf_tag(attrs: &str, tag: &str) -> String {
    // Match `tag "value";` (standard GTF v2.2 attribute format)
    for part in attrs.split(';') {
        let p = part.trim();
        if let Some(rest) = p.strip_prefix(tag) {
            let rest = rest.trim();
            if let Some(inner) = rest.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
                return inner.to_string();
            }
        }
    }
    String::new()
}

fn parse_gtf(
    path: &str,
    tag: &str,
    chr_filter: &Option<FxHashSet<String>>,
    feat_filter: &Option<FxHashSet<String>>,
) -> Result<Vec<IntervalFeat>, String> {
    let reader = open_input(path)?;
    let mut feats = Vec::new();
    for line in BufReader::new(reader).lines() {
        let line = line.map_err(|e| format!("reading GTF {}: {}", path, e))?;
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = t.split('\t').collect();
        if cols.len() < 9 {
            continue;
        }
        let chr = cols[0];
        if let Some(ref cf) = chr_filter {
            if !cf.contains(&chr.to_lowercase()) {
                continue;
            }
        }
        if let Some(ref ff) = feat_filter {
            if !ff.contains(&cols[2].to_lowercase()) {
                continue;
            }
        }
        let s1: usize = cols[3]
            .parse()
            .map_err(|_| format!("invalid GTF start: {}", cols[3]))?;
        let e1: usize = cols[4]
            .parse()
            .map_err(|_| format!("invalid GTF end: {}", cols[4]))?;
        let strand = if cols[6] == "-" { '-' } else { '+' };
        let name = extract_gtf_tag(cols[8], tag);
        feats.push(IntervalFeat {
            chr: chr.as_bytes().to_vec(),
            start1: s1,
            end1: e1,
            strand,
            name,
        });
    }
    Ok(feats)
}

fn extract_interval(
    seq: &[u8],
    qual: Option<&[u8]>,
    feat: &IntervalFeat,
    up: usize,
    down: usize,
    only_flank: bool,
) -> Option<(String, Vec<u8>, Option<Vec<u8>>)> {
    let len = seq.len();
    if len == 0 || feat.start1 == 0 || feat.start1 > feat.end1 {
        return None;
    }
    let s1 = feat.start1 as i64;
    let e1 = feat.end1 as i64;
    let l = len as i64;
    let u = up as i64;
    let d = down as i64;

    let (r_start, r_end, suffix) = if only_flank {
        if up > 0 && down > 0 {
            return None;
        }
        if up > 0 {
            if feat.strand == '+' {
                ((s1 - u).max(1), (s1 - 1).min(l), format!("_usf:{}", up))
            } else {
                ((e1 + 1).max(1), (e1 + u).min(l), format!("_usf:{}", up))
            }
        } else if down > 0 {
            if feat.strand == '+' {
                ((e1 + 1).max(1), (e1 + d).min(l), format!("_dsf:{}", down))
            } else {
                ((s1 - d).max(1), (s1 - 1).min(l), format!("_dsf:{}", down))
            }
        } else {
            (s1.max(1), e1.min(l), String::new())
        }
    } else {
        let mut suf = String::new();
        if up > 0 {
            suf.push_str(&format!("_us:{}", up));
        }
        if down > 0 {
            suf.push_str(&format!("_ds:{}", down));
        }
        if feat.strand == '+' {
            ((s1 - u).max(1), (e1 + d).min(l), suf)
        } else {
            ((s1 - d).max(1), (e1 + u).min(l), suf)
        }
    };

    if r_start > r_end || r_start > l || r_end < 1 {
        return None;
    }
    let lo = (r_start - 1) as usize;
    let hi = r_end as usize;
    let mut sub_seq = seq[lo..hi].to_vec();
    let mut sub_qual = qual.map(|q| q[lo..hi].to_vec());
    if feat.strand == '-' {
        revcomp_inplace(&mut sub_seq, false);
        if let Some(ref mut sq) = sub_qual {
            reverse_inplace(sq);
        }
    }

    let chr_str = String::from_utf8_lossy(&feat.chr);
    let hdr = format!(
        "{}_{}-{}:{}{} {}",
        chr_str, feat.start1, feat.end1, feat.strand, suffix, feat.name
    );
    Some((hdr, sub_seq, sub_qual))
}

pub fn run(args: &[String]) -> Result<(), String> {
    let specs = vec![
        FlagSpec { short: Some('r'), long: "region", kind: ArgKind::Value },
        FlagSpec { short: Some('R'), long: "region-coord", kind: ArgKind::Bool },
        FlagSpec { short: None, long: "bed", kind: ArgKind::Value },
        FlagSpec { short: None, long: "gtf", kind: ArgKind::Value },
        FlagSpec { short: None, long: "gtf-tag", kind: ArgKind::Value },
        FlagSpec { short: None, long: "feature", kind: ArgKind::MultiCsv },
        FlagSpec { short: None, long: "chr", kind: ArgKind::MultiCsv },
        FlagSpec { short: Some('u'), long: "up-stream", kind: ArgKind::Value },
        FlagSpec { short: Some('d'), long: "down-stream", kind: ArgKind::Value },
        FlagSpec { short: Some('f'), long: "only-flank", kind: ArgKind::Bool },
        FlagSpec { short: Some('U'), long: "update-faidx", kind: ArgKind::Bool },
    ];
    let parsed = parse_args(args, &specs)?;
    if parsed.help {
        print!("{}", help_text());
        return Ok(());
    }

    let region_str = parsed.val("region");
    let bed_path = parsed.val("bed");
    let gtf_path = parsed.val("gtf");
    let up = parsed.val_usize("up-stream", 0)?;
    let down = parsed.val_usize("down-stream", 0)?;
    let only_flank = parsed.flag("only-flank");
    let region_coord = parsed.flag("region-coord");
    let id_parser = IdParser::from_global(&parsed.global)?;
    let line_width = parsed.global.line_width;
    let files = parsed.input_files()?;

    let chr_list = parsed.multi("chr");
    let chr_filter_exact: Option<FxHashSet<Vec<u8>>> = if chr_list.is_empty() {
        None
    } else {
        Some(chr_list.iter().map(|s| s.as_bytes().to_vec()).collect())
    };
    let chr_filter: Option<FxHashSet<String>> = if chr_list.is_empty() {
        None
    } else {
        Some(chr_list.into_iter().map(|s| s.to_lowercase()).collect())
    };

    if let Some(rstr) = region_str {
        let (s, e) = parse_region_str(rstr)?;
        struct RegionState {
            s: i64,
            e: i64,
            up: usize,
            down: usize,
            only_flank: bool,
            region_coord: bool,
            line_width: usize,
            id_parser: IdParser,
            chr_filter: Option<FxHashSet<Vec<u8>>>,
        }
        let st = RegionState {
            s,
            e,
            up,
            down,
            only_flank,
            region_coord,
            line_width,
            id_parser,
            chr_filter: chr_filter_exact,
        };
        return run_parallel_files(
            &files,
            parsed.global.threads,
            &parsed.global.out_file,
            parsed.global.compress_level,
            &st,
            |st, chunk, out| {
                let mut scratch = Vec::new();
                let mut hdr_buf = Vec::new();
                for_each_record_in_chunk(chunk, &mut scratch, |rec| {
                    let id = st.id_parser.parse_id(rec.name);
                    if let Some(ref cf) = st.chr_filter {
                        if !cf.contains(id) {
                            return Ok(());
                        }
                    }
                    let Some((lo0, hi0)) = resolve_region(rec.seq.len(), st.s, st.e) else {
                        let name: &[u8] = if st.chr_filter.is_some() {
                            hdr_buf.clear();
                            hdr_buf.extend_from_slice(id);
                            hdr_buf.extend_from_slice(format!("_{}-{} ", st.s, st.e).as_bytes());
                            hdr_buf.extend_from_slice(id);
                            &hdr_buf
                        } else {
                            rec.name
                        };
                        write_record(
                            out,
                            name,
                            b"",
                            rec.qual.map(|_| &b""[..]),
                            st.line_width,
                        );
                        return Ok(());
                    };
                    let s1 = lo0 + 1;
                    let e1 = hi0;
                    let len = rec.seq.len();
                    let (lo, hi) = if st.only_flank {
                        if st.up > 0 {
                            let a = s1.saturating_sub(1 + st.up);
                            let b = s1.saturating_sub(1);
                            (a, b)
                        } else if st.down > 0 {
                            let a = e1.min(len);
                            let b = (e1 + st.down).min(len);
                            (a, b)
                        } else {
                            (lo0, hi0)
                        }
                    } else {
                        (lo0.saturating_sub(st.up), (hi0 + st.down).min(len))
                    };
                    if lo >= hi {
                        write_record(
                            out,
                            rec.name,
                            b"",
                            rec.qual.map(|_| &b""[..]),
                            st.line_width,
                        );
                        return Ok(());
                    }
                    let name: &[u8] = if st.chr_filter.is_some() {
                        hdr_buf.clear();
                        hdr_buf.extend_from_slice(id);
                        hdr_buf.extend_from_slice(format!("_{}-{} ", lo + 1, hi).as_bytes());
                        hdr_buf.extend_from_slice(id);
                        &hdr_buf
                    } else if st.region_coord {
                        let (id, desc) = st.id_parser.split_id_desc(rec.name);
                        hdr_buf.clear();
                        hdr_buf.extend_from_slice(id);
                        hdr_buf.extend_from_slice(format!(":{}-{} ", lo + 1, hi).as_bytes());
                        hdr_buf.extend_from_slice(desc);
                        &hdr_buf
                    } else {
                        rec.name
                    };
                    write_record(
                        out,
                        name,
                        &rec.seq[lo..hi],
                        rec.qual.map(|q| &q[lo..hi]),
                        st.line_width,
                    );
                    Ok(())
                })
            },
        );
    }

    let feat_list = parsed.multi("feature");
    let feat_filter: Option<FxHashSet<String>> = if feat_list.is_empty() {
        None
    } else {
        Some(feat_list.into_iter().map(|s| s.to_lowercase()).collect())
    };

    let feats = if let Some(bp) = bed_path {
        parse_bed(bp, &chr_filter)?
    } else if let Some(gp) = gtf_path {
        let tag = parsed.val("gtf-tag").unwrap_or("gene_id");
        parse_gtf(gp, tag, &chr_filter, &feat_filter)?
    } else {
        return Err("subseq requires one of -r/--region, --bed, or --gtf".into());
    };

    // Group features by sequence ID (preserving feature order per sequence ID)
    let mut by_chr: FxHashMap<Vec<u8>, Vec<usize>> = FxHashMap::default();
    for (idx, f) in feats.iter().enumerate() {
        by_chr.entry(f.chr.clone()).or_default().push(idx);
    }

    let mut out = OutputWriter::create(&parsed.global.out_file, parsed.global.compress_level)?;
    let mut out_buf = Vec::with_capacity(256 * 1024);

    for path in &files {
        let reader = open_input(path)?;
        for_each_record(reader, |rec| {
            let id = id_parser.parse_id(rec.name);
            if let Some(indices) = by_chr.get(id) {
                for &idx in indices {
                    if let Some((hdr, sub_seq, sub_qual)) =
                        extract_interval(rec.seq, rec.qual, &feats[idx], up, down, only_flank)
                    {
                        write_record(
                            &mut out_buf,
                            hdr.as_bytes(),
                            &sub_seq,
                            sub_qual.as_deref(),
                            line_width,
                        );
                        if out_buf.len() >= 256 * 1024 {
                            out.write_all(&out_buf)?;
                            out_buf.clear();
                        }
                    }
                }
            }
            Ok(())
        })?;
    }
    if !out_buf.is_empty() {
        out.write_all(&out_buf)?;
    }
    out.finish()?;
    Ok(())
}
