//! Clean-room implementation of `bcftools 1.13 norm`.
//! Supports `-f <ref.fa>`, `-c e|w|x|s`, parsimonious left-alignment, `-m -|+TYPE`, `-d`/`-D`, `-w`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::bcf::{encode_vcf_line_to_bcf, BcfEncodeScratch};
use crate::cmd::{init_rayon_pool, split_slab_lines};
use crate::io::{LineCursor, OutputFormat, VariantReader, VariantWriter};
use crate::region::RegionSet;
use crate::simd::{colon_subfield, format_field_index, parse_gt_alleles};
use crate::vcf::{
    classify_site, VcfHeader, VcfLineView, VTYPE_INDEL, VTYPE_SNP,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CheckRefMode {
    Exit,
    Warn,
    Exclude,
    Set,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MultiMode {
    None,
    Split(u8), // bitmask: SNP | INDEL | 0xff for any
    Join(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DupMode {
    None,
    Snps,
    Indels,
    Both,
    All,
    Exact,
}

struct NormOpts {
    input: PathBuf,
    output: Option<PathBuf>,
    out_fmt: OutputFormat,
    comp_level: u32,
    threads: usize,
    no_version: bool,
    fasta_ref: Option<PathBuf>,
    check_ref: CheckRefMode,
    do_not_normalize: bool,
    multi_mode: MultiMode,
    dup_mode: DupMode,
    site_win: usize,
    regions_arg: Option<String>,
    regions_file: Option<String>,
    targets_arg: Option<String>,
    targets_file: Option<String>,
}

fn parse_multi_spec(s: &str) -> io::Result<MultiMode> {
    if s.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty -m spec"));
    }
    let dir = s.as_bytes()[0];
    let rest = &s[1..];
    let mask = match rest {
        "" | "both" => VTYPE_SNP | VTYPE_INDEL,
        "snps" => VTYPE_SNP,
        "indels" => VTYPE_INDEL,
        "any" => 0xff,
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unknown -m type '{}'", s),
            ));
        }
    };
    match dir {
        b'-' => Ok(MultiMode::Split(mask)),
        b'+' => Ok(MultiMode::Join(mask)),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("expected -m -|+TYPE, got '{}'", s),
        )),
    }
}

fn parse_dup_spec(s: &str) -> io::Result<DupMode> {
    match s {
        "none" => Ok(DupMode::None),
        "snps" => Ok(DupMode::Snps),
        "indels" => Ok(DupMode::Indels),
        "both" => Ok(DupMode::Both),
        "all" => Ok(DupMode::All),
        "exact" => Ok(DupMode::Exact),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("unknown -d mode '{}'", s),
        )),
    }
}

fn parse_args(args: &[String]) -> io::Result<NormOpts> {
    let mut opts = NormOpts {
        input: PathBuf::from("-"),
        output: None,
        out_fmt: OutputFormat::Vcf,
        comp_level: 6,
        threads: 1,
        no_version: false,
        fasta_ref: None,
        check_ref: CheckRefMode::Warn,
        do_not_normalize: false,
        multi_mode: MultiMode::None,
        dup_mode: DupMode::None,
        site_win: 1000,
        regions_arg: None,
        regions_file: None,
        targets_arg: None,
        targets_file: None,
    };
    let mut pos = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        let next_val = |i: &mut usize, flag: &str| -> io::Result<String> {
            *i += 1;
            args.get(*i).cloned().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("missing value for {}", flag),
                )
            })
        };
        match a.as_str() {
            "--no-version" => opts.no_version = true,
            "-N" | "--do-not-normalize" => opts.do_not_normalize = true,
            "-D" | "--remove-duplicates" => opts.dup_mode = DupMode::Exact,
            "-f" | "--fasta-ref" => opts.fasta_ref = Some(PathBuf::from(next_val(&mut i, a)?)),
            "-c" | "--check-ref" => {
                let v = next_val(&mut i, a)?;
                opts.check_ref = match v.as_str() {
                    "e" => CheckRefMode::Exit,
                    "w" => CheckRefMode::Warn,
                    "x" => CheckRefMode::Exclude,
                    "s" => CheckRefMode::Set,
                    _ => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("invalid -c '{}', expected e|w|x|s", v),
                        ));
                    }
                };
            }
            "-m" | "--multiallelics" => {
                opts.multi_mode = parse_multi_spec(&next_val(&mut i, a)?)?
            }
            "-d" | "--rm-dup" => opts.dup_mode = parse_dup_spec(&next_val(&mut i, a)?)?,
            "-w" | "--site-win" => {
                opts.site_win = next_val(&mut i, a)?.parse().unwrap_or(1000);
            }
            "-o" | "--output" => opts.output = Some(PathBuf::from(next_val(&mut i, a)?)),
            "-O" | "--output-type" => {
                let (f, lvl) = OutputFormat::parse(&next_val(&mut i, a)?)?;
                opts.out_fmt = f;
                if let Some(l) = lvl {
                    opts.comp_level = l;
                }
            }
            "-l" | "--compression-level" => {
                let n: i32 = next_val(&mut i, a)?.parse().unwrap_or(6);
                opts.comp_level = if n < 0 { 6 } else { (n as u32).min(9) };
            }
            "-r" | "--regions" => opts.regions_arg = Some(next_val(&mut i, a)?),
            "-R" | "--regions-file" => opts.regions_file = Some(next_val(&mut i, a)?),
            "-t" | "--targets" => opts.targets_arg = Some(next_val(&mut i, a)?),
            "-T" | "--targets-file" => opts.targets_file = Some(next_val(&mut i, a)?),
            "--threads" | "-@" => {
                opts.threads = next_val(&mut i, a)?.parse::<usize>().unwrap_or(1).max(1);
            }
            s if s.starts_with("-m") && s.len() >= 3 => opts.multi_mode = parse_multi_spec(&s[2..])?,
            s if s.starts_with("-d") && s.len() >= 3 => opts.dup_mode = parse_dup_spec(&s[2..])?,
            s if s.starts_with("-f") && s.len() >= 3 => {
                opts.fasta_ref = Some(PathBuf::from(&s[2..]))
            }
            s if s.starts_with("-c") && s.len() >= 3 => {
                opts.check_ref = match &s[2..] {
                    "e" => CheckRefMode::Exit,
                    "w" => CheckRefMode::Warn,
                    "x" => CheckRefMode::Exclude,
                    "s" => CheckRefMode::Set,
                    _ => CheckRefMode::Warn,
                };
            }
            s if s.starts_with("-O") && s.len() >= 3 => {
                let (f, lvl) = OutputFormat::parse(&s[2..])?;
                opts.out_fmt = f;
                if let Some(l) = lvl {
                    opts.comp_level = l;
                }
            }
            s if s.starts_with("-o") && s.len() >= 3 => opts.output = Some(PathBuf::from(&s[2..])),
            s if s.starts_with("-@") && s.len() >= 3 => {
                opts.threads = s[2..].parse::<usize>().unwrap_or(1).max(1);
            }
            s if s.starts_with("--threads=") => {
                opts.threads = s["--threads=".len()..].parse::<usize>().unwrap_or(1).max(1);
            }
            "-s" | "--strict-filter" | "--force" | "-a" | "--atomize" => {}
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("norm: unrecognized option '{}'", s),
                ));
            }
            _ => pos.push(a.clone()),
        }
        i += 1;
    }
    if let Some(p) = pos.first() {
        opts.input = PathBuf::from(p);
    }
    Ok(opts)
}

/// Fast in-memory FASTA reference store (loads sequences uppercase for O(1) slice lookups).
struct FastaRef {
    seqs: FxHashMap<String, Vec<u8>>,
}

impl FastaRef {
    fn load(path: &Path) -> io::Result<Self> {
        let f = File::open(path)?;
        let mut r = BufReader::with_capacity(1024 * 1024, f);
        let mut seqs: FxHashMap<String, Vec<u8>> = FxHashMap::default();
        let mut cur_name: Option<String> = None;
        let mut cur_seq: Vec<u8> = Vec::new();
        let mut line = String::new();
        loop {
            line.clear();
            let n = r.read_line(&mut line)?;
            if n == 0 {
                break;
            }
            let t = line.trim_end_matches(|c| c == '\n' || c == '\r');
            if let Some(rest) = t.strip_prefix('>') {
                if let Some(name) = cur_name.take() {
                    seqs.insert(name, std::mem::take(&mut cur_seq));
                }
                let id = rest.split_whitespace().next().unwrap_or(rest).to_string();
                cur_name = Some(id);
            } else if cur_name.is_some() {
                for &b in t.as_bytes() {
                    if !b.is_ascii_whitespace() {
                        cur_seq.push(b.to_ascii_uppercase());
                    }
                }
            }
        }
        if let Some(name) = cur_name {
            seqs.insert(name, cur_seq);
        }
        Ok(Self { seqs })
    }

    #[inline]
    fn get_slice(&self, chrom: &str, pos1: u64, len: usize) -> Option<&[u8]> {
        let seq = self.seqs.get(chrom)?;
        let start = pos1.checked_sub(1)? as usize;
        let end = start.checked_add(len)?;
        if end <= seq.len() {
            Some(&seq[start..end])
        } else {
            None
        }
    }

    #[inline]
    fn get_base(&self, chrom: &str, pos1: u64) -> Option<u8> {
        let seq = self.seqs.get(chrom)?;
        let idx = pos1.checked_sub(1)? as usize;
        seq.get(idx).copied()
    }
}

#[derive(Clone)]
struct NormRecord {
    chrom: String,
    pos: u64,
    id: Vec<u8>,
    ref_a: Vec<u8>,
    alts: Vec<Vec<u8>>,
    qual: Vec<u8>,
    filter: Vec<u8>,
    info: Vec<u8>,
    format: Option<Vec<u8>>,
    samples: Vec<Vec<u8>>,
}

impl NormRecord {
    fn from_line(line: &[u8]) -> io::Result<Self> {
        let v = VcfLineView::parse(line)?;
        let alts = if v.alt == b"." || v.alt.is_empty() {
            Vec::new()
        } else {
            v.alt.split(|&b| b == b',').map(|s| s.to_vec()).collect()
        };
        let mut samples = Vec::new();
        if let Some(sraw) = v.samples_slice {
            if !sraw.is_empty() {
                for sc in sraw.split(|&b| b == b'\t') {
                    samples.push(sc.to_vec());
                }
            }
        }
        Ok(Self {
            chrom: String::from_utf8_lossy(v.chrom).into_owned(),
            pos: v.pos,
            id: v.id.to_vec(),
            ref_a: v.ref_allele.to_vec(),
            alts,
            qual: v.qual.to_vec(),
            filter: v.filter.to_vec(),
            info: v.info.to_vec(),
            format: v.format.map(|f| f.to_vec()),
            samples,
        })
    }

    fn to_vcf_line(&self, out: &mut Vec<u8>) {
        let mut ibuf = itoa::Buffer::new();
        out.extend_from_slice(self.chrom.as_bytes());
        out.push(b'\t');
        out.extend_from_slice(ibuf.format(self.pos).as_bytes());
        out.push(b'\t');
        out.extend_from_slice(&self.id);
        out.push(b'\t');
        out.extend_from_slice(&self.ref_a);
        out.push(b'\t');
        if self.alts.is_empty() {
            out.push(b'.');
        } else {
            for (i, a) in self.alts.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                out.extend_from_slice(a);
            }
        }
        out.push(b'\t');
        out.extend_from_slice(&self.qual);
        out.push(b'\t');
        out.extend_from_slice(&self.filter);
        out.push(b'\t');
        out.extend_from_slice(&self.info);
        if let Some(ref fmt) = self.format {
            out.push(b'\t');
            out.extend_from_slice(fmt);
            for s in &self.samples {
                out.push(b'\t');
                out.extend_from_slice(s);
            }
        }
    }

    fn alt_joined(&self) -> Vec<u8> {
        if self.alts.is_empty() {
            return b".".to_vec();
        }
        let mut v = Vec::new();
        for (i, a) in self.alts.iter().enumerate() {
            if i > 0 {
                v.push(b',');
            }
            v.extend_from_slice(a);
        }
        v
    }
}

/// Tan-Abecasis-Kang parsimonious left-alignment algorithm.
fn left_align_and_trim(rec: &mut NormRecord, fasta: Option<&FastaRef>) {
    if rec.alts.is_empty() {
        return;
    }
    // Skip symbolic/breakend alleles
    for a in &rec.alts {
        if a.is_empty() || a == b"*" || a[0] == b'<' || memchr::memchr2(b'[', b']', a).is_some() {
            return;
        }
    }

    // Step 1: Trim right & extend left when any allele would become empty
    loop {
        let last_r = match rec.ref_a.last() {
            Some(&b) => b.to_ascii_uppercase(),
            None => break,
        };
        let all_same_end = rec
            .alts
            .iter()
            .all(|a| a.last().map(|&b| b.to_ascii_uppercase()) == Some(last_r));
        if !all_same_end {
            break;
        }
        let any_len_1 = rec.ref_a.len() == 1 || rec.alts.iter().any(|a| a.len() == 1);
        if any_len_1 {
            // Need to left-extend by 1 base if fasta available and pos > 1
            let Some(fa) = fasta else { break };
            if rec.pos <= 1 {
                break;
            }
            let Some(prev_base) = fa.get_base(&rec.chrom, rec.pos - 1) else {
                break;
            };
            rec.pos -= 1;
            rec.ref_a.pop();
            rec.ref_a.insert(0, prev_base);
            for a in &mut rec.alts {
                a.pop();
                a.insert(0, prev_base);
            }
        } else {
            rec.ref_a.pop();
            for a in &mut rec.alts {
                a.pop();
            }
        }
    }

    // Step 2: Trim common leading bases while all alleles have length >= 2
    while rec.ref_a.len() >= 2 && rec.alts.iter().all(|a| a.len() >= 2) {
        let first_r = rec.ref_a[0].to_ascii_uppercase();
        if rec
            .alts
            .iter()
            .all(|a| a[0].to_ascii_uppercase() == first_r)
        {
            rec.pos += 1;
            rec.ref_a.remove(0);
            for a in &mut rec.alts {
                a.remove(0);
            }
        } else {
            break;
        }
    }
}

/// Split a multiallelic `NormRecord` into biallelic `NormRecord`s (updating INFO Number=A/R and GT).
fn split_multiallelic(rec: &NormRecord, header: &VcfHeader, mask: u8) -> Vec<NormRecord> {
    if rec.alts.len() <= 1 {
        return vec![rec.clone()];
    }
    let alt_joined = rec.alt_joined();
    let (site_mask, _) = classify_site(&rec.ref_a, &alt_joined);
    if mask != 0xff && (site_mask & mask) == 0 {
        return vec![rec.clone()];
    }

    let gt_idx = rec
        .format
        .as_deref()
        .and_then(|f| format_field_index(f, b"GT"));
    let mut out = Vec::with_capacity(rec.alts.len());

    for (ai, alt) in rec.alts.iter().enumerate() {
        let target_allele = (ai + 1) as i32;
        let new_info = subset_info_for_alt(&rec.info, header, ai);
        let mut new_samples = Vec::with_capacity(rec.samples.len());
        if let Some(gidx) = gt_idx {
            let mut gt_tmp = Vec::with_capacity(4);
            for scol in &rec.samples {
                new_samples.push(remap_sample_for_split(scol, gidx, target_allele, &mut gt_tmp));
            }
        } else {
            new_samples = rec.samples.clone();
        }
        out.push(NormRecord {
            chrom: rec.chrom.clone(),
            pos: rec.pos,
            id: rec.id.clone(),
            ref_a: rec.ref_a.clone(),
            alts: vec![alt.clone()],
            qual: rec.qual.clone(),
            filter: rec.filter.clone(),
            info: new_info,
            format: rec.format.clone(),
            samples: new_samples,
        });
    }
    out
}

fn subset_info_for_alt(info: &[u8], header: &VcfHeader, alt_idx: usize) -> Vec<u8> {
    if info == b"." || info.is_empty() {
        return info.to_vec();
    }
    let mut out = Vec::with_capacity(info.len());
    let mut first = true;
    for entry in info.split(|&b| b == b';') {
        if entry.is_empty() {
            continue;
        }
        if !first {
            out.push(b';');
        }
        first = false;
        if let Some(eq) = memchr::memchr(b'=', entry) {
            let k = &entry[..eq];
            let v = &entry[eq + 1..];
            let kstr = std::str::from_utf8(k).unwrap_or("");
            if let Some(tdef) = header.infos.get(kstr) {
                if tdef.number == "A" {
                    let parts: Vec<&[u8]> = v.split(|&b| b == b',').collect();
                    out.extend_from_slice(k);
                    out.push(b'=');
                    if let Some(p) = parts.get(alt_idx) {
                        out.extend_from_slice(p);
                    } else {
                        out.push(b'.');
                    }
                    continue;
                } else if tdef.number == "R" {
                    let parts: Vec<&[u8]> = v.split(|&b| b == b',').collect();
                    out.extend_from_slice(k);
                    out.push(b'=');
                    if let Some(p0) = parts.first() {
                        out.extend_from_slice(p0);
                    } else {
                        out.push(b'.');
                    }
                    out.push(b',');
                    if let Some(pa) = parts.get(alt_idx + 1) {
                        out.extend_from_slice(pa);
                    } else {
                        out.push(b'.');
                    }
                    continue;
                }
            }
        }
        out.extend_from_slice(entry);
    }
    if out.is_empty() {
        out.push(b'.');
    }
    out
}

fn remap_sample_for_split(
    scol: &[u8],
    gt_idx: usize,
    target_allele: i32,
    gt_tmp: &mut Vec<(i32, bool)>,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(scol.len());
    for (fi, sub) in scol.split(|&b| b == b':').enumerate() {
        if fi > 0 {
            out.push(b':');
        }
        if fi == gt_idx {
            parse_gt_alleles(sub, gt_tmp);
            for (p, &(a, ph)) in gt_tmp.iter().enumerate() {
                if p > 0 {
                    out.push(if ph { b'|' } else { b'/' });
                }
                if a < 0 {
                    out.push(b'.');
                } else if a == target_allele {
                    out.push(b'1');
                } else {
                    out.push(b'0');
                }
            }
        } else {
            out.extend_from_slice(sub);
        }
    }
    out
}

/// Join two records at the same `(chrom, pos)` into one multiallelic record.
fn merge_two_records(base: &mut NormRecord, other: &NormRecord, header: &VcfHeader) {
    // Harmonize REF lengths if one is longer (pad shorter REF & its ALTs with trailing REF suffix)
    if other.ref_a.len() > base.ref_a.len() {
        let suffix = &other.ref_a[base.ref_a.len()..];
        base.ref_a.extend_from_slice(suffix);
        for a in &mut base.alts {
            a.extend_from_slice(suffix);
        }
    }
    let suffix_for_other: &[u8] = if base.ref_a.len() > other.ref_a.len() {
        &base.ref_a[other.ref_a.len()..]
    } else {
        b""
    };

    // Map each ALT of `other` into `base.alts`
    let mut allele_map: Vec<usize> = Vec::with_capacity(other.alts.len() + 1);
    allele_map.push(0); // REF -> 0
    let mut added_new_alt = false;
    for oa in &other.alts {
        let mut padded = oa.clone();
        padded.extend_from_slice(suffix_for_other);
        if let Some(idx) = base.alts.iter().position(|ba| ba == &padded) {
            allele_map.push(idx + 1);
        } else {
            base.alts.push(padded);
            allele_map.push(base.alts.len());
            added_new_alt = true;
        }
    }

    // Merge Number=A INFO tags (e.g. AC, AF) when a new ALT was appended
    if added_new_alt && base.info != b"." && other.info != b"." {
        let mut new_info = Vec::with_capacity(base.info.len() + other.info.len());
        let mut first = true;
        for entry in base.info.split(|&b| b == b';') {
            if entry.is_empty() {
                continue;
            }
            if !first {
                new_info.push(b';');
            }
            first = false;
            if let Some(eq) = memchr::memchr(b'=', entry) {
                let k = &entry[..eq];
                let kstr = std::str::from_utf8(k).unwrap_or("");
                if let Some(tdef) = header.infos.get(kstr) {
                    if tdef.number == "A" {
                        new_info.extend_from_slice(entry);
                        if let Some(Some(ov)) = crate::simd::info_field_lookup(&other.info, k) {
                            new_info.push(b',');
                            new_info.extend_from_slice(ov);
                        }
                        continue;
                    }
                }
            }
            new_info.extend_from_slice(entry);
        }
        base.info = new_info;
    }

    // Merge GT alleles when samples exist
    if let (Some(bfmt), Some(ofmt)) = (base.format.as_deref(), other.format.as_deref()) {
        if let (Some(bg), Some(og)) = (
            format_field_index(bfmt, b"GT"),
            format_field_index(ofmt, b"GT"),
        ) {
            let mut btmp = Vec::new();
            let mut otmp = Vec::new();
            let mut ibuf = itoa::Buffer::new();
            for si in 0..base.samples.len().min(other.samples.len()) {
                let bgt = colon_subfield(&base.samples[si], bg).unwrap_or(b".");
                let ogt = colon_subfield(&other.samples[si], og).unwrap_or(b".");
                parse_gt_alleles(bgt, &mut btmp);
                parse_gt_alleles(ogt, &mut otmp);
                let mut merged = btmp.clone();
                for (p, &(oa, oph)) in otmp.iter().enumerate() {
                    if oa > 0 {
                        let mapped = allele_map[oa as usize] as i32;
                        if p < merged.len() && merged[p].0 <= 0 {
                            merged[p] = (mapped, merged[p].1 || oph);
                        } else if let Some(slot) = merged.iter_mut().find(|x| x.0 == 0) {
                            slot.0 = mapped;
                        }
                    }
                }
                let mut new_scol = Vec::with_capacity(base.samples[si].len() + 4);
                for (fi, sub) in base.samples[si].split(|&b| b == b':').enumerate() {
                    if fi > 0 {
                        new_scol.push(b':');
                    }
                    if fi == bg {
                        for (p, &(a, ph)) in merged.iter().enumerate() {
                            if p > 0 {
                                new_scol.push(if ph { b'|' } else { b'/' });
                            }
                            if a < 0 {
                                new_scol.push(b'.');
                            } else {
                                new_scol.extend_from_slice(ibuf.format(a).as_bytes());
                            }
                        }
                    } else {
                        new_scol.extend_from_slice(sub);
                    }
                }
                base.samples[si] = new_scol;
            }
        }
    }
}

fn is_dup(prev: &NormRecord, cur: &NormRecord, mode: DupMode) -> bool {
    if prev.chrom != cur.chrom || prev.pos != cur.pos {
        return false;
    }
    match mode {
        DupMode::None => false,
        DupMode::All => true,
        DupMode::Exact => prev.ref_a == cur.ref_a && prev.alts == cur.alts,
        DupMode::Snps => {
            let (m1, _) = classify_site(&prev.ref_a, &prev.alt_joined());
            let (m2, _) = classify_site(&cur.ref_a, &cur.alt_joined());
            (m1 & VTYPE_SNP) != 0 && (m2 & VTYPE_SNP) != 0
        }
        DupMode::Indels => {
            let (m1, _) = classify_site(&prev.ref_a, &prev.alt_joined());
            let (m2, _) = classify_site(&cur.ref_a, &cur.alt_joined());
            (m1 & VTYPE_INDEL) != 0 && (m2 & VTYPE_INDEL) != 0
        }
        DupMode::Both => {
            let (m1, _) = classify_site(&prev.ref_a, &prev.alt_joined());
            let (m2, _) = classify_site(&cur.ref_a, &cur.alt_joined());
            ((m1 & VTYPE_SNP) != 0 && (m2 & VTYPE_SNP) != 0)
                || ((m1 & VTYPE_INDEL) != 0 && (m2 & VTYPE_INDEL) != 0)
        }
    }
}

pub fn run(args: &[String]) -> io::Result<()> {
    let opts = parse_args(args)?;
    if opts.fasta_ref.is_none()
        && opts.multi_mode == MultiMode::None
        && opts.dup_mode == DupMode::None
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "norm: expected -a, -f, -m, -D or -d option",
        ));
    }
    init_rayon_pool(opts.threads);

    let fasta_opt = match &opts.fasta_ref {
        Some(p) => Some(FastaRef::load(p)?),
        None => None,
    };

    let mut reader = VariantReader::open(&opts.input, opts.threads)?;
    let mut out_header = reader.header.clone();
    if !opts.no_version {
        out_header.append_version_lines("norm", args);
    }

    let regions_opt: Option<RegionSet> = if let Some(ref r) = opts.regions_arg {
        Some(RegionSet::parse_list(r, false)?)
    } else if let Some(ref rf) = opts.regions_file {
        Some(RegionSet::parse_file(rf, false)?)
    } else {
        None
    };
    let targets_opt: Option<RegionSet> = if let Some(ref t) = opts.targets_arg {
        Some(RegionSet::parse_list(t, true)?)
    } else if let Some(ref tf) = opts.targets_file {
        Some(RegionSet::parse_file(tf, true)?)
    } else {
        None
    };
    if let Some(ref rset) = regions_opt {
        let _ = reader.try_enable_region_index(rset)?;
    }

    let mut writer = VariantWriter::open(
        opts.output.as_deref(),
        opts.out_fmt,
        opts.comp_level,
        opts.threads,
    )?;
    writer.write_header(&out_header, opts.out_fmt)?;

    // Ultra-fast parallel slab path when not joining multiallelics and not deduplicating
    if !matches!(opts.multi_mode, MultiMode::Join(_)) && opts.dup_mode == DupMode::None {
        return run_norm_parallel(
            reader,
            &out_header,
            &opts,
            fasta_opt.as_ref(),
            regions_opt.as_ref(),
            targets_opt.as_ref(),
            writer,
        );
    }

    let mut cursor = LineCursor::new(reader, opts.threads);
    // Sliding window keyed by (pos, seq) for the current chromosome
    let mut cur_chrom = String::new();
    let mut win: BTreeMap<(u64, u64), NormRecord> = BTreeMap::new();
    let mut seq_id = 0u64;
    let mut out_buf = Vec::with_capacity(1024 * 1024);
    let mut line_buf = Vec::with_capacity(1024);
    let mut bcf_scratch = BcfEncodeScratch::new();
    let mut last_emitted: Option<NormRecord> = None;

    let emit_record = |rec: NormRecord,
                           last_emitted: &mut Option<NormRecord>,
                           out_buf: &mut Vec<u8>,
                           line_buf: &mut Vec<u8>,
                           bcf_scratch: &mut BcfEncodeScratch|
     -> io::Result<()> {
        if opts.dup_mode != DupMode::None {
            if let Some(ref prev) = last_emitted {
                if is_dup(prev, &rec, opts.dup_mode) {
                    return Ok(());
                }
            }
        }
        line_buf.clear();
        rec.to_vcf_line(line_buf);
        if opts.out_fmt.is_bcf() {
            let fv = VcfLineView::parse(line_buf)?;
            encode_vcf_line_to_bcf(&fv, &out_header, bcf_scratch, out_buf)?;
        } else {
            out_buf.extend_from_slice(line_buf);
            out_buf.push(b'\n');
        }
        if opts.dup_mode != DupMode::None {
            *last_emitted = Some(rec);
        }
        Ok(())
    };

    let flush_window = |win: &mut BTreeMap<(u64, u64), NormRecord>,
                        up_to_pos: Option<u64>,
                        last_emitted: &mut Option<NormRecord>,
                        out_buf: &mut Vec<u8>,
                        line_buf: &mut Vec<u8>,
                        bcf_scratch: &mut BcfEncodeScratch,
                        writer: &mut VariantWriter|
     -> io::Result<()> {
        let mut to_emit: Vec<NormRecord> = Vec::new();
        while let Some((&(p, _), _)) = win.iter().next() {
            if let Some(lim) = up_to_pos {
                if p > lim {
                    break;
                }
            }
            let (_, rec) = win.pop_first().unwrap();
            if let MultiMode::Join(jmask) = opts.multi_mode {
                if let Some(prev) = to_emit.last_mut() {
                    if prev.chrom == rec.chrom && prev.pos == rec.pos {
                        let (m1, _) = classify_site(&prev.ref_a, &prev.alt_joined());
                        let (m2, _) = classify_site(&rec.ref_a, &rec.alt_joined());
                        let can_join = jmask == 0xff
                            || ((m1 & jmask) != 0 && (m2 & jmask) != 0 && (m1 & m2) != 0);
                        if can_join {
                            merge_two_records(prev, &rec, &out_header);
                            continue;
                        }
                    }
                }
            }
            to_emit.push(rec);
        }
        for rec in to_emit {
            emit_record(rec, last_emitted, out_buf, line_buf, bcf_scratch)?;
            if out_buf.len() >= 512 * 1024 {
                writer.write_bytes(out_buf)?;
                out_buf.clear();
            }
        }
        Ok(())
    };

    while let Some(raw) = cursor.next_line()? {
        let view = VcfLineView::parse(&raw)?;
        if let Some(ref rset) = regions_opt {
            if !rset.matches_bytes(view.chrom, view.pos, view.end_pos()) {
                continue;
            }
        }
        if let Some(ref tset) = targets_opt {
            if !tset.matches_bytes(view.chrom, view.pos, view.end_pos()) {
                continue;
            }
        }
        let mut rec = NormRecord::from_line(&raw)?;

        // Check reference allele against FASTA if provided
        if let Some(ref fa) = fasta_opt {
            if let Some(ref_slice) = fa.get_slice(&rec.chrom, rec.pos, rec.ref_a.len()) {
                let matches = crate::simd::eq_ignore_ascii_case_bytes(&rec.ref_a, ref_slice);
                if !matches {
                    match opts.check_ref {
                        CheckRefMode::Exit => {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "Reference allele mismatch at {}:{} (VCF={}, FASTA={})",
                                    rec.chrom,
                                    rec.pos,
                                    String::from_utf8_lossy(&rec.ref_a),
                                    String::from_utf8_lossy(ref_slice)
                                ),
                            ));
                        }
                        CheckRefMode::Exclude => continue,
                        CheckRefMode::Set => {
                            rec.ref_a = ref_slice.to_vec();
                        }
                        CheckRefMode::Warn => {}
                    }
                }
            }
        }

        if rec.chrom != cur_chrom {
            flush_window(
                &mut win,
                None,
                &mut last_emitted,
                &mut out_buf,
                &mut line_buf,
                &mut bcf_scratch,
                &mut writer,
            )?;
            cur_chrom = rec.chrom.clone();
            last_emitted = None;
        }

        let orig_pos = rec.pos;
        let sub_recs = match opts.multi_mode {
            MultiMode::Split(smask) => split_multiallelic(&rec, &out_header, smask),
            _ => vec![rec],
        };

        for mut r in sub_recs {
            if fasta_opt.is_some() && !opts.do_not_normalize {
                left_align_and_trim(&mut r, fasta_opt.as_ref());
            }
            seq_id += 1;
            win.insert((r.pos, seq_id), r);
        }

        if win.len() > opts.site_win {
            let safe_lim = orig_pos.saturating_sub(opts.site_win as u64);
            flush_window(
                &mut win,
                Some(safe_lim),
                &mut last_emitted,
                &mut out_buf,
                &mut line_buf,
                &mut bcf_scratch,
                &mut writer,
            )?;
        }
    }

    flush_window(
        &mut win,
        None,
        &mut last_emitted,
        &mut out_buf,
        &mut line_buf,
        &mut bcf_scratch,
        &mut writer,
    )?;
    if !out_buf.is_empty() {
        writer.write_bytes(&out_buf)?;
    }
    writer.finish()
}

/// Zero-allocation fast-path parallel normalizer for `-f ref.fa` and/or `-m -TYPE`.
/// Preserves exact sliding-window coordinate ordering when left-alignment shifts an indel earlier.
fn run_norm_parallel(
    mut reader: VariantReader,
    out_header: &VcfHeader,
    opts: &NormOpts,
    fasta_opt: Option<&FastaRef>,
    regions_opt: Option<&RegionSet>,
    targets_opt: Option<&RegionSet>,
    mut writer: VariantWriter,
) -> io::Result<()> {
    let split_mask = match opts.multi_mode {
        MultiMode::Split(m) => Some(m),
        _ => None,
    };

    // Each normalized item stores (new_pos, orig_pos, chrom_bytes, line_bytes) only when window sorting is needed;
    // when no record in a chunk shifts left, we write directly to a contiguous byte buffer with ZERO per-line Vecs!
    struct ChunkResult {
        any_shifted: bool,
        direct_buf: Vec<u8>,
        records: Vec<(Vec<u8>, u64, Vec<u8>)>, // populated only if any_shifted
    }

    let mut slab = Vec::with_capacity(4 * 1024 * 1024);

    while reader.next_unified_vcf_slab(&mut slab, opts.threads)? {
        let chunks = split_slab_lines(&slab, opts.threads);
        let process_chunk = |chunk: &[u8]| -> io::Result<ChunkResult> {
            let mut out = Vec::with_capacity(chunk.len());
            let mut records: Vec<(Vec<u8>, u64, Vec<u8>)> = Vec::new();
            let mut any_shifted = false;
            let mut tmp_line = Vec::with_capacity(1024);
            let mut scratch = BcfEncodeScratch::new();
            let mut pos = 0usize;

            let push_out = |line: &[u8],
                            chrom: &[u8],
                            new_pos: u64,
                            shifted_now: bool,
                            any_shifted: &mut bool,
                            out: &mut Vec<u8>,
                            records: &mut Vec<(Vec<u8>, u64, Vec<u8>)>,
                            scratch: &mut BcfEncodeScratch|
             -> io::Result<()> {
                if shifted_now && !*any_shifted {
                    // Convert previously buffered lines in `out` into `records` once (rare path)
                    *any_shifted = true;
                    if !opts.out_fmt.is_bcf() {
                        let mut p = 0usize;
                        while p < out.len() {
                            let e = memchr::memchr(b'\n', &out[p..])
                                .map(|r| p + r)
                                .unwrap_or(out.len());
                            let l = &out[p..e];
                            p = (e + 1).min(out.len());
                            if !l.is_empty() {
                                let (tabs, _) = crate::simd::find_first_tabs::<2>(l);
                                let cp = crate::simd::parse_u64_fast(&l[tabs[0] + 1..tabs[1]])
                                    .unwrap_or(0);
                                records.push((l[..tabs[0]].to_vec(), cp, l.to_vec()));
                            }
                        }
                        out.clear();
                    }
                }
                if *any_shifted && !opts.out_fmt.is_bcf() {
                    records.push((chrom.to_vec(), new_pos, line.to_vec()));
                } else if opts.out_fmt.is_bcf() {
                    let fv = VcfLineView::parse(line)?;
                    encode_vcf_line_to_bcf(&fv, out_header, scratch, out)?;
                } else {
                    out.extend_from_slice(line);
                    out.push(b'\n');
                }
                Ok(())
            };

            while pos < chunk.len() {
                let end = memchr::memchr(b'\n', &chunk[pos..])
                    .map(|r| pos + r)
                    .unwrap_or(chunk.len());
                let mut raw = &chunk[pos..end];
                pos = (end + 1).min(chunk.len());
                if raw.ends_with(b"\r") {
                    raw = &raw[..raw.len() - 1];
                }
                if raw.is_empty() || raw[0] == b'#' {
                    continue;
                }
                let view = VcfLineView::parse(raw)?;
                if let Some(rset) = regions_opt {
                    if !rset.matches_bytes(view.chrom, view.pos, view.end_pos()) {
                        continue;
                    }
                }
                if let Some(tset) = targets_opt {
                    if !tset.matches_bytes(view.chrom, view.pos, view.end_pos()) {
                        continue;
                    }
                }

                // Fast check REF against FASTA
                let mut ref_override: Option<&[u8]> = None;
                if let Some(fa) = fasta_opt {
                    let cstr = std::str::from_utf8(view.chrom).unwrap_or("");
                    if let Some(ref_slice) = fa.get_slice(cstr, view.pos, view.ref_allele.len()) {
                        if !crate::simd::eq_ignore_ascii_case_bytes(view.ref_allele, ref_slice) {
                            match opts.check_ref {
                                CheckRefMode::Exit => {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        format!(
                                            "Reference allele mismatch at {}:{}",
                                            cstr, view.pos
                                        ),
                                    ));
                                }
                                CheckRefMode::Exclude => continue,
                                CheckRefMode::Set => ref_override = Some(ref_slice),
                                CheckRefMode::Warn => {}
                            }
                        }
                    }
                }

                // ULTRA-FAST ZERO-ALLOCATION PATH:
                // Biallelic (no comma in ALT), REF matches FASTA, and either:
                // - 1bp SNP (`ref.len()==1 && alt.len()==1`), OR
                // - already parsimonious (last base differs and first base differs or len==1)
                let is_multi = memchr::memchr(b',', view.alt).is_some();
                let do_norm = fasta_opt.is_some() && !opts.do_not_normalize;
                if ref_override.is_none() && (!is_multi || split_mask.is_none()) {
                    let already_norm = !do_norm
                        || view.alt == b"."
                        || (!is_multi
                            && view.ref_allele.len() == 1
                            && view.alt.len() == 1)
                        || (!is_multi
                            && !view.ref_allele.is_empty()
                            && !view.alt.is_empty()
                            && !view.ref_allele[view.ref_allele.len() - 1]
                                .eq_ignore_ascii_case(&view.alt[view.alt.len() - 1])
                            && (view.ref_allele.len() == 1
                                || view.alt.len() == 1
                                || !view.ref_allele[0].eq_ignore_ascii_case(&view.alt[0])));

                    if already_norm {
                        push_out(
                            raw,
                            view.chrom,
                            view.pos,
                            false,
                            &mut any_shifted,
                            &mut out,
                            &mut records,
                            &mut scratch,
                        )?;
                        continue;
                    }
                }

                // Slow path (indels that actually need left-alignment/trimming, multiallelic splits, or -c s)
                let mut rec = NormRecord::from_line(raw)?;
                if let Some(rs) = ref_override {
                    rec.ref_a = rs.to_vec();
                }
                let orig_pos = rec.pos;
                let sub_recs = match split_mask {
                    Some(sm) => split_multiallelic(&rec, out_header, sm),
                    None => vec![rec],
                };
                for mut r in sub_recs {
                    if do_norm {
                        left_align_and_trim(&mut r, fasta_opt);
                    }
                    let shifted = r.pos < orig_pos;
                    tmp_line.clear();
                    r.to_vcf_line(&mut tmp_line);
                    push_out(
                        &tmp_line,
                        r.chrom.as_bytes(),
                        r.pos,
                        shifted,
                        &mut any_shifted,
                        &mut out,
                        &mut records,
                        &mut scratch,
                    )?;
                }
            }

            if any_shifted && !records.is_empty() {
                // Stable sort within each contiguous chromosome block
                let mut start = 0usize;
                while start < records.len() {
                    let mut end = start + 1;
                    while end < records.len() && records[end].0 == records[start].0 {
                        end += 1;
                    }
                    records[start..end].sort_by_key(|r| r.1);
                    start = end;
                }
                out.clear();
                for (_, _, line) in &records {
                    out.extend_from_slice(line);
                    out.push(b'\n');
                }
                records.clear();
            }

            Ok(ChunkResult {
                any_shifted,
                direct_buf: out,
                records,
            })
        };

        if opts.threads > 1 && chunks.len() > 1 {
            let parts: io::Result<Vec<ChunkResult>> =
                chunks.par_iter().map(|c| process_chunk(c)).collect();
            for p in parts? {
                writer.write_bytes(&p.direct_buf)?;
            }
        } else if !chunks.is_empty() {
            let p = process_chunk(chunks[0])?;
            writer.write_bytes(&p.direct_buf)?;
        }
    }
    writer.finish()
}
