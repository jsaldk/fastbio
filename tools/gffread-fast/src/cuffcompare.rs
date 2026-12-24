//! Clean-room Cuffcompare v2.2.1 compatible transcript/intron-chain comparison.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::cli::CuffcompareArgs;
use crate::gff::{parse_gff, GffOptions, Segment, Strand, Transcript};
use crate::mmap::MappedBytes;

#[derive(Clone, Debug)]
struct MatchInfo {
    class_code: char,
    ref_idx: Option<usize>,
    ref_gene: String,
    ref_id: String,
    ref_match_len: u32,
}

#[inline]
fn exons_overlap(a: &[Segment], b: &[Segment]) -> bool {
    let mut i = 0;
    let mut j = 0;
    while i < a.len() && j < b.len() {
        if a[i].end < b[j].start {
            i += 1;
        } else if b[j].end < a[i].start {
            j += 1;
        } else {
            return true;
        }
    }
    false
}

#[inline]
fn intron_coords(tx: &Transcript) -> Vec<(u32, u32)> {
    let mut v = Vec::with_capacity(tx.exons.len().saturating_sub(1));
    for w in tx.exons.windows(2) {
        v.push((w[0].end, w[1].start));
    }
    v
}

#[inline]
fn intervals_overlap(a0: u32, a1: u32, b0: u32, b1: u32) -> bool {
    a0 <= b1 && b0 <= a1
}

#[inline]
fn has_intron_overlap(qi: &[(u32, u32)], ri: &[(u32, u32)]) -> bool {
    // Cuffcompare 'j' triggers when at least one splice junction coordinate (donor or acceptor) is shared.
    for &(qs, qe) in qi {
        for &(rs, re) in ri {
            if qs == rs || qe == re {
                return true;
            }
        }
    }
    false
}

#[inline]
fn is_subchain(small: &[(u32, u32)], big: &[(u32, u32)]) -> bool {
    if small.is_empty() || small.len() >= big.len() {
        return false;
    }
    let mut j = 0;
    while j + small.len() <= big.len() {
        if &big[j..j + small.len()] == small {
            return true;
        }
        j += 1;
    }
    false
}

#[inline]
fn single_exon_match(q: &Transcript, r: &Transcript, e_tol: u32) -> bool {
    let ds = q.start.abs_diff(r.start);
    let de = q.end.abs_diff(r.end);
    ds <= e_tol && de <= e_tol && intervals_overlap(q.start, q.end, r.start, r.end)
}

#[inline]
fn ref_display_gene(r: &Transcript) -> String {
    r.display_gene().unwrap_or(&r.id).to_string()
}

fn classify_pair(q: &Transcript, q_introns: &[(u32, u32)], r: &Transcript, r_introns: &[(u32, u32)], e_tol: u32) -> char {
    let same_strand = q.strand == r.strand || q.strand == Strand::Unstranded || r.strand == Strand::Unstranded;
    let opp_strand = (q.strand == Strand::Plus && r.strand == Strand::Minus)
        || (q.strand == Strand::Minus && r.strand == Strand::Plus);

    if same_strand {
        // Exact intron chain match (or single-exon match within terminal tolerance)
        if !q_introns.is_empty() && q_introns == r_introns {
            return '=';
        }
        if q_introns.is_empty() && r_introns.is_empty() && single_exon_match(q, r, e_tol) {
            return '=';
        }
        // Contained transcript (all query exons inside reference bounds & subchain)
        if q.start >= r.start.saturating_sub(e_tol) && q.end <= r.end.saturating_add(e_tol) {
            if !q_introns.is_empty() && is_subchain(q_introns, r_introns) {
                return 'c';
            }
            if q_introns.is_empty() && r.exons.iter().any(|e| q.start >= e.start && q.end <= e.end) {
                return 'c';
            }
        }
        // Multi-exon novel isoform sharing at least one splice junction
        if !q_introns.is_empty() && !r_introns.is_empty() && has_intron_overlap(q_introns, r_introns) {
            return 'j';
        }
        // Single-exon overlapping reference intron/exon boundary
        if q_introns.is_empty() && !r_introns.is_empty() && exons_overlap(&q.exons, &r.exons) {
            return 'e';
        }
        // Generic exonic overlap
        if exons_overlap(&q.exons, &r.exons) {
            return 'o';
        }
        // Fully contained within a reference intron
        if !r_introns.is_empty() && r_introns.iter().any(|&(s, e)| q.start > s && q.end < e) {
            return 'i';
        }
    } else if opp_strand {
        if exons_overlap(&q.exons, &r.exons) {
            return 'x';
        }
        if !r_introns.is_empty() && r_introns.iter().any(|&(s, e)| q.start > s && q.end < e) {
            return 's';
        }
    }
    'u'
}

fn class_priority(c: char) -> u8 {
    match c {
        '=' => 10,
        'c' => 9,
        'j' => 8,
        'e' => 7,
        'o' => 6,
        'i' => 5,
        'x' => 4,
        's' => 3,
        'p' => 2,
        _ => 0,
    }
}

fn cluster_loci(txs: &[Transcript]) -> (Vec<usize>, usize) {
    let mut loci = vec![0usize; txs.len()];
    let mut next_locus = 0usize;
    let mut by_chr_strand: HashMap<(String, u8), (u32, usize)> = HashMap::new();
    for (i, tx) in txs.iter().enumerate() {
        let sk = match tx.strand {
            Strand::Plus => 0,
            Strand::Minus => 1,
            Strand::Unstranded => 2,
        };
        let key = (tx.seqid.clone(), sk);
        if let Some((cur_end, cur_loc)) = by_chr_strand.get_mut(&key) {
            if tx.start <= *cur_end {
                if tx.end > *cur_end {
                    *cur_end = tx.end;
                }
                loci[i] = *cur_loc;
                continue;
            }
        }
        next_locus += 1;
        loci[i] = next_locus;
        by_chr_strand.insert(key, (tx.end, next_locus));
    }
    (loci, next_locus)
}

fn merged_bases(segs: &mut [(u32, u32)]) -> u64 {
    if segs.is_empty() {
        return 0;
    }
    segs.sort_unstable();
    let mut total = 0u64;
    let (mut cs, mut ce) = segs[0];
    for &(s, e) in &segs[1..] {
        if s <= ce + 1 {
            if e > ce {
                ce = e;
            }
        } else {
            total += (ce - cs + 1) as u64;
            cs = s;
            ce = e;
        }
    }
    total += (ce - cs + 1) as u64;
    total
}

fn overlap_bases(a: &[(u32, u32)], b: &[(u32, u32)]) -> u64 {
    let mut i = 0;
    let mut j = 0;
    let mut total = 0u64;
    while i < a.len() && j < b.len() {
        let s = a[i].0.max(b[j].0);
        let e = a[i].1.min(b[j].1);
        if s <= e {
            total += (e - s + 1) as u64;
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    total
}

fn merge_intervals(mut v: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    if v.is_empty() {
        return v;
    }
    v.sort_unstable();
    let mut out = Vec::with_capacity(v.len());
    let (mut cs, mut ce) = v[0];
    for (s, e) in v.into_iter().skip(1) {
        if s <= ce + 1 {
            if e > ce {
                ce = e;
            }
        } else {
            out.push((cs, ce));
            cs = s;
            ce = e;
        }
    }
    out.push((cs, ce));
    out
}

pub fn run_cuffcompare(args: &CuffcompareArgs, raw_cmdline: &str) -> Result<(), String> {
    let mut inputs = args.inputs.clone();
    if let Some(ref list_path) = args.input_list {
        let txt = std::fs::read_to_string(list_path)
            .map_err(|e| format!("failed to read -i file '{}': {e}", list_path.display()))?;
        for l in txt.lines() {
            let t = l.trim();
            if !t.is_empty() {
                inputs.push(t.to_string());
            }
        }
    }
    if inputs.is_empty() {
        return Err("no input GTF/GFF files provided".into());
    }

    let simd_level = args.simd.resolve();
    let gff_opts = GffOptions {
        decode_url: false,
        keep_full_attrs: false,
        track_override: None,
        chr_map: None,
        warn_dups: args.verbose,
        simd_level,
        keep_non_transcript: false,
        first_exon_attrs_only: false,
        seq_desc: None,
        merge_close_exons: false,
        force_exons: false,
    };

    let ref_txs: Vec<Transcript> = if let Some(ref rpath) = args.ref_gff {
        let mb = MappedBytes::open_auto_gz(rpath)
            .map_err(|e| format!("failed to open reference '{}': {e}", rpath.display()))?;
        let mut txs = parse_gff(mb.as_slice(), &gff_opts)
            .map_err(|e| format!("failed to parse reference: {e}"))?
            .transcripts;
        if args.discard_single_exon_both || args.discard_single_exon_ref {
            txs.retain(|t| t.exons.len() > 1);
        }
        txs
    } else {
        Vec::new()
    };

    // Index reference transcripts by seqid for fast matching
    let ref_introns: Vec<Vec<(u32, u32)>> = ref_txs.iter().map(intron_coords).collect();
    let mut ref_by_chr: HashMap<&str, Vec<usize>> = HashMap::new();
    for (ri, r) in ref_txs.iter().enumerate() {
        ref_by_chr.entry(r.seqid.as_str()).or_default().push(ri);
    }

    let first_input = &inputs[0];
    let q_mb = MappedBytes::open_auto_gz(first_input)
        .map_err(|e| format!("failed to open input '{}': {e}", first_input))?;
    let mut q_txs = parse_gff(q_mb.as_slice(), &gff_opts)
        .map_err(|e| format!("failed to parse input '{}': {e}", first_input))?
        .transcripts;
    if args.discard_single_exon_both {
        q_txs.retain(|t| t.exons.len() > 1);
    }

    let q_introns: Vec<Vec<(u32, u32)>> = q_txs.iter().map(intron_coords).collect();
    let mut matches: Vec<MatchInfo> = Vec::with_capacity(q_txs.len());
    let mut ref_hit_map: BTreeMap<usize, Vec<(char, String, String)>> = BTreeMap::new();
    let mut matched_intron_chains = 0usize;

    for (qi, q) in q_txs.iter().enumerate() {
        let mut best_prio = 0u8;
        let mut best = MatchInfo {
            class_code: 'u',
            ref_idx: None,
            ref_gene: "-".into(),
            ref_id: "-".into(),
            ref_match_len: 0,
        };
        if let Some(cands) = ref_by_chr.get(q.seqid.as_str()) {
            for &ri in cands {
                let r = &ref_txs[ri];
                if r.end + args.exon_tol < q.start {
                    continue;
                }
                if r.start > q.end + args.exon_tol {
                    break;
                }
                let cc = classify_pair(q, &q_introns[qi], r, &ref_introns[ri], args.exon_tol);
                let pr = class_priority(cc);
                if pr > best_prio {
                    best_prio = pr;
                    best = MatchInfo {
                        class_code: cc,
                        ref_idx: Some(ri),
                        ref_gene: ref_display_gene(r),
                        ref_id: r.id.clone(),
                        ref_match_len: r.exon_len(),
                    };
                    if cc == '=' {
                        break;
                    }
                }
            }
        }
        if best.class_code == '=' && !q_introns[qi].is_empty() {
            matched_intron_chains += 1;
        }
        if let Some(ri) = best.ref_idx {
            let qg = q.display_gene().unwrap_or(&q.id).to_string();
            ref_hit_map
                .entry(ri)
                .or_default()
                .push((best.class_code, qg, q.id.clone()));
        }
        matches.push(best);
    }

    let (q_loci, n_q_loci) = cluster_loci(&q_txs);
    let (_r_loci, n_r_loci) = cluster_loci(&ref_txs);

    let prefix = &args.out_prefix;
    let base_name = Path::new(first_input)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| first_input.clone());
    let prefix_base = Path::new(prefix)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| prefix.clone());
    let input_dir = Path::new(first_input).parent();

    // .tmap and .refmap (unless -T): stock cuffcompare writes <input_dir>/<prefix_base>.<input_base>.{tmap,refmap}
    if !args.no_tmap_refmap {
        let sidecar_prefix = match input_dir {
            Some(d) if !d.as_os_str().is_empty() => format!("{}/{}.{}", d.display(), prefix_base, base_name),
            _ => format!("{prefix_base}.{base_name}"),
        };
        let tmap_path = format!("{sidecar_prefix}.tmap");
        let mut tw = BufWriter::new(File::create(&tmap_path).map_err(|e| format!("create {tmap_path}: {e}"))?);
        writeln!(
            tw,
            "ref_gene_id\tref_id\tclass_code\tcuff_gene_id\tcuff_id\tFMI\tFPKM\tFPKM_conf_lo\tFPKM_conf_hi\tcov\tlen\tmajor_iso_id\tref_match_len"
        )
        .map_err(|e| e.to_string())?;
        for (qi, q) in q_txs.iter().enumerate() {
            let m = &matches[qi];
            let qg = q.display_gene().unwrap_or(&q.id);
            writeln!(
                tw,
                "{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{}\t{}\t{}",
                m.ref_gene,
                m.ref_id,
                m.class_code,
                qg,
                q.id,
                q.fmi,
                q.fpkm,
                q.conf_lo,
                q.conf_hi,
                q.cov,
                q.exon_len(),
                q.id,
                m.ref_match_len
            )
            .map_err(|e| e.to_string())?;
        }

        let refmap_path = format!("{sidecar_prefix}.refmap");
        let mut rw = BufWriter::new(File::create(&refmap_path).map_err(|e| format!("create {refmap_path}: {e}"))?);
        writeln!(rw, "ref_gene_id\tref_id\tclass_code\tcuff_id_list").map_err(|e| e.to_string())?;
        for (ri, hits) in &ref_hit_map {
            let r = &ref_txs[*ri];
            let best_cc = hits.iter().map(|h| h.0).max_by_key(|&c| class_priority(c)).unwrap_or('=');
            let list: Vec<String> = hits.iter().map(|h| format!("{}|{}", h.1, h.2)).collect();
            writeln!(rw, "{}\t{}\t{}\t{}", ref_display_gene(r), r.id, best_cc, list.join(","))
                .map_err(|e| e.to_string())?;
        }
    }

    // .tracking
    let tracking_path = format!("{prefix}.tracking");
    let mut trw = BufWriter::new(File::create(&tracking_path).map_err(|e| format!("create {tracking_path}: {e}"))?);
    for (qi, q) in q_txs.iter().enumerate() {
        let m = &matches[qi];
        let qg = q.display_gene().unwrap_or(&q.id);
        let ref_col = if m.ref_idx.is_some() {
            format!("{}|{}", m.ref_gene, m.ref_id)
        } else {
            "-".into()
        };
        writeln!(
            trw,
            "{}_{:08}\tXLOC_{:06}\t{}\t{}\tq1:{}|{}|{}|{:.6}|{:.6}|{:.6}|{:.6}|-",
            args.cprefix,
            qi + 1,
            q_loci[qi],
            ref_col,
            m.class_code,
            qg,
            q.id,
            q.fmi,
            q.fpkm,
            q.conf_lo,
            q.conf_hi,
            q.cov
        )
        .map_err(|e| e.to_string())?;
    }

    // .loci
    let loci_path = format!("{prefix}.loci");
    let mut lw = BufWriter::new(File::create(&loci_path).map_err(|e| format!("create {loci_path}: {e}"))?);
    let mut locus_members: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (qi, &lid) in q_loci.iter().enumerate() {
        locus_members.entry(lid).or_default().push(qi);
    }
    for (lid, idxs) in &locus_members {
        let q0 = &q_txs[idxs[0]];
        let l_start = idxs.iter().map(|&i| q_txs[i].start).min().unwrap_or(q0.start);
        let l_end = idxs.iter().map(|&i| q_txs[i].end).max().unwrap_or(q0.end);
        let ref_ids: Vec<String> = idxs
            .iter()
            .filter_map(|&i| {
                if matches[i].ref_idx.is_some() {
                    Some(format!("{}|{}", matches[i].ref_gene, matches[i].ref_id))
                } else {
                    None
                }
            })
            .collect();
        let ref_col = if ref_ids.is_empty() { "-".to_string() } else { ref_ids.join(",") };
        let q_ids: Vec<&str> = idxs.iter().map(|&i| q_txs[i].id.as_str()).collect();
        writeln!(
            lw,
            "XLOC_{:06}\t{}[{}]{}-{}\t{}\t{}",
            lid,
            q0.seqid,
            q0.strand.as_char(),
            l_start,
            l_end,
            ref_col,
            q_ids.join(",")
        )
        .map_err(|e| e.to_string())?;
    }

    // .combined.gtf
    let comb_path = format!("{prefix}.combined.gtf");
    let mut cw = BufWriter::new(File::create(&comb_path).map_err(|e| format!("create {comb_path}: {e}"))?);
    for (qi, q) in q_txs.iter().enumerate() {
        let m = &matches[qi];
        if !args.include_contained && m.class_code == 'c' {
            continue;
        }
        let tcons = format!("{}_{:08}", args.cprefix, qi + 1);
        let xloc = format!("XLOC_{:06}", q_loci[qi]);
        let gname = q.display_gene().unwrap_or(&q.id);
        for (ei, e) in q.exons.iter().enumerate() {
            write!(
                cw,
                "{}\t{}\texon\t{}\t{}\t.\t{}\t.\tgene_id \"{}\"; transcript_id \"{}\"; exon_number \"{}\"; gene_name \"{}\"; oId \"{}\";",
                q.seqid, q.source, e.start, e.end, q.strand.as_char(), xloc, tcons, ei + 1, gname, q.id
            )
            .map_err(|e| e.to_string())?;
            if m.ref_idx.is_some() {
                write!(cw, " nearest_ref \"{}\";", m.ref_id).map_err(|e| e.to_string())?;
            }
            writeln!(cw, " class_code \"{}\"; tss_id \"TSS{}\";", m.class_code, q_loci[qi])
                .map_err(|e| e.to_string())?;
        }
    }

    // Compute exact Sn / Sp summary statistics
    let mut r_exons_set: HashSet<(&str, u32, u32)> = HashSet::new();
    let mut q_exons_set: HashSet<(&str, u32, u32)> = HashSet::new();
    let mut r_introns_set: HashSet<(&str, u32, u32)> = HashSet::new();
    let mut q_introns_set: HashSet<(&str, u32, u32)> = HashSet::new();
    let mut r_bases_chr: HashMap<&str, Vec<(u32, u32)>> = HashMap::new();
    let mut q_bases_chr: HashMap<&str, Vec<(u32, u32)>> = HashMap::new();
    let mut r_multi = 0usize;
    let mut q_multi = 0usize;

    for (ri, r) in ref_txs.iter().enumerate() {
        if r.exons.len() > 1 { r_multi += 1; }
        for e in &r.exons {
            r_exons_set.insert((r.seqid.as_str(), e.start, e.end));
            r_bases_chr.entry(r.seqid.as_str()).or_default().push((e.start, e.end));
        }
        for &iv in &ref_introns[ri] {
            r_introns_set.insert((r.seqid.as_str(), iv.0, iv.1));
        }
    }
    for (qi, q) in q_txs.iter().enumerate() {
        if q.exons.len() > 1 { q_multi += 1; }
        for e in &q.exons {
            q_exons_set.insert((q.seqid.as_str(), e.start, e.end));
            q_bases_chr.entry(q.seqid.as_str()).or_default().push((e.start, e.end));
        }
        for &iv in &q_introns[qi] {
            q_introns_set.insert((q.seqid.as_str(), iv.0, iv.1));
        }
    }

    let exon_match = r_exons_set.intersection(&q_exons_set).count();
    let intron_match = r_introns_set.intersection(&q_introns_set).count();
    let tx_match = matches.iter().filter(|m| m.class_code == '=').count();

    let mut r_base_total = 0u64;
    let mut q_base_total = 0u64;
    let mut base_ov = 0u64;
    for (chr, segs) in &r_bases_chr {
        let mut copy = segs.clone();
        r_base_total += merged_bases(&mut copy);
        if let Some(qs) = q_bases_chr.get(chr) {
            let rm = merge_intervals(segs.clone());
            let qm = merge_intervals(qs.clone());
            base_ov += overlap_bases(&rm, &qm);
        }
    }
    for segs in q_bases_chr.values() {
        let mut copy = segs.clone();
        q_base_total += merged_bases(&mut copy);
    }

    let pct = |num: f64, den: f64| if den > 0.0 { 100.0 * num / den } else { 0.0 };
    let base_sn = pct(base_ov as f64, r_base_total as f64);
    let base_sp = pct(base_ov as f64, q_base_total as f64);
    let ex_sn = pct(exon_match as f64, r_exons_set.len() as f64);
    let ex_sp = pct(exon_match as f64, q_exons_set.len() as f64);
    let in_sn = pct(intron_match as f64, r_introns_set.len() as f64);
    let in_sp = pct(intron_match as f64, q_introns_set.len() as f64);
    let ic_sn = pct(matched_intron_chains as f64, r_multi as f64);
    let ic_sp = pct(matched_intron_chains as f64, q_multi as f64);
    let tx_sn = pct(tx_match as f64, ref_txs.len() as f64);
    let tx_sp = pct(tx_match as f64, q_txs.len() as f64);

    let matching_loci = ref_hit_map
        .iter()
        .filter(|(_, hits)| hits.iter().any(|h| h.0 == '='))
        .count()
        .min(n_r_loci)
        .min(n_q_loci);
    let loc_sn = pct(matching_loci as f64, n_r_loci as f64);
    let loc_sp = pct(matching_loci as f64, n_q_loci as f64);

    let multi_loci = locus_members.values().filter(|v| v.len() > 1).count();
    let tpl = if n_q_loci > 0 { q_txs.len() as f64 / n_q_loci as f64 } else { 0.0 };

    let stats_path = format!("{prefix}.stats");
    let mut sw = BufWriter::new(File::create(&stats_path).map_err(|e| format!("create {stats_path}: {e}"))?);
    writeln!(sw, "# Cuffcompare v2.2.1 | Command line was:").map_err(|e| e.to_string())?;
    writeln!(sw, "#{raw_cmdline}").map_err(|e| e.to_string())?;
    writeln!(sw, "#").map_err(|e| e.to_string())?;
    writeln!(sw, "\n#= Summary for dataset: {first_input} :").map_err(|e| e.to_string())?;
    writeln!(
        sw,
        "#     Query mRNAs : {:>7} in {:>7} loci  ({} multi-exon transcripts)",
        q_txs.len(), n_q_loci, q_multi
    )
    .map_err(|e| e.to_string())?;
    writeln!(
        sw,
        "#            ({} multi-transcript loci, ~{:.1} transcripts per locus)",
        multi_loci, tpl
    )
    .map_err(|e| e.to_string())?;
    if !ref_txs.is_empty() {
        writeln!(
            sw,
            "# Reference mRNAs : {:>7} in {:>7} loci  ({} multi-exon)",
            ref_txs.len(), n_r_loci, r_multi
        )
        .map_err(|e| e.to_string())?;
        writeln!(sw, "# Super-loci w/ reference transcripts: {:>8}", matching_loci).map_err(|e| e.to_string())?;
        writeln!(sw, "#--------------------|   Sn   |  Sp   |  fSn |  fSp  ").map_err(|e| e.to_string())?;
        writeln!(sw, "        Base level: \t{base_sn:5.1}\t{base_sp:5.1}\t  - \t  - ").map_err(|e| e.to_string())?;
        writeln!(sw, "        Exon level: \t{ex_sn:5.1}\t{ex_sp:5.1}\t{ex_sn:5.1}\t{ex_sp:5.1}").map_err(|e| e.to_string())?;
        writeln!(sw, "      Intron level: \t{in_sn:5.1}\t{in_sp:5.1}\t{in_sn:5.1}\t{in_sp:5.1}").map_err(|e| e.to_string())?;
        writeln!(sw, "Intron chain level: \t{ic_sn:5.1}\t{ic_sp:5.1}\t{ic_sn:5.1}\t{ic_sp:5.1}").map_err(|e| e.to_string())?;
        writeln!(sw, "  Transcript level: \t{tx_sn:5.1}\t{tx_sp:5.1}\t{tx_sn:5.1}\t{tx_sp:5.1}").map_err(|e| e.to_string())?;
        writeln!(sw, "       Locus level: \t{loc_sn:5.1}\t{loc_sp:5.1}\t{loc_sn:5.1}\t{loc_sp:5.1}").map_err(|e| e.to_string())?;
        writeln!(sw, "\n     Matching intron chains: {:>7}", matched_intron_chains).map_err(|e| e.to_string())?;
        writeln!(sw, "              Matching loci: {:>7}", matching_loci).map_err(|e| e.to_string())?;
        let missed_ex = r_exons_set.len().saturating_sub(exon_match);
        let novel_ex = q_exons_set.len().saturating_sub(exon_match);
        let missed_in = r_introns_set.len().saturating_sub(intron_match);
        let novel_in = q_introns_set.len().saturating_sub(intron_match);
        let missed_loc = n_r_loci.saturating_sub(matching_loci);
        let novel_loc = n_q_loci.saturating_sub(matching_loci);
        writeln!(sw, "\n          Missed exons: {:>7}/{}\t({:5.1}%)", missed_ex, r_exons_set.len(), pct(missed_ex as f64, r_exons_set.len() as f64)).map_err(|e| e.to_string())?;
        writeln!(sw, "           Novel exons: {:>7}/{}\t({:5.1}%)", novel_ex, q_exons_set.len(), pct(novel_ex as f64, q_exons_set.len() as f64)).map_err(|e| e.to_string())?;
        writeln!(sw, "        Missed introns: {:>7}/{}\t({:5.1}%)", missed_in, r_introns_set.len(), pct(missed_in as f64, r_introns_set.len() as f64)).map_err(|e| e.to_string())?;
        writeln!(sw, "         Novel introns: {:>7}/{}\t({:5.1}%)", novel_in, q_introns_set.len(), pct(novel_in as f64, q_introns_set.len() as f64)).map_err(|e| e.to_string())?;
        writeln!(sw, "           Missed loci: {:>7}/{}\t({:5.1}%)", missed_loc, n_r_loci, pct(missed_loc as f64, n_r_loci as f64)).map_err(|e| e.to_string())?;
        writeln!(sw, "            Novel loci: {:>7}/{}\t({:5.1}%)", novel_loc, n_q_loci, pct(novel_loc as f64, n_q_loci as f64)).map_err(|e| e.to_string())?;
    }
    writeln!(sw, "\n Total union super-loci across all input datasets: {n_q_loci} ").map_err(|e| e.to_string())?;
    Ok(())
}
