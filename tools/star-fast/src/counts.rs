//! Splice junction (`SJ.out.tab`), gene count (`ReadsPerGene.out.tab`), and
//! run statistics (`Log.final.out`) aggregation with exact STAR 2.7.1a semantics.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::align::{motif_category, AlignmentHit, MateAlign, ReadResult, UnmappedReason};
use crate::cli::Config;
use crate::gtf::AnnotatedSj;
use crate::index::GenomeIndex;

#[derive(Clone, Copy, Debug, Default)]
pub struct SjStats {
    pub strand: u8,
    pub motif: u8,
    pub annotated: bool,
    pub unique_reads: u64,
    pub multimap_reads: u64,
    pub max_overhang: u32,
}

#[derive(Clone, Debug, Default)]
pub struct RunStats {
    pub input_reads: u64,
    pub total_input_bases: u64,
    pub unique_reads: u64,
    pub unique_mapped_bases: u64,
    pub unique_mismatches: u64,
    pub unique_del_count: u64,
    pub unique_del_bases: u64,
    pub unique_ins_count: u64,
    pub unique_ins_bases: u64,
    pub splices_total: u64,
    pub splices_annotated: u64,
    pub splices_gtag: u64,
    pub splices_gcag: u64,
    pub splices_atac: u64,
    pub splices_noncan: u64,
    pub multi_reads: u64,
    pub too_many_loci_reads: u64,
    pub unmapped_mismatches: u64,
    pub unmapped_short: u64,
    pub unmapped_other: u64,
}

impl RunStats {
    pub fn merge(&mut self, other: &RunStats) {
        self.input_reads += other.input_reads;
        self.total_input_bases += other.total_input_bases;
        self.unique_reads += other.unique_reads;
        self.unique_mapped_bases += other.unique_mapped_bases;
        self.unique_mismatches += other.unique_mismatches;
        self.unique_del_count += other.unique_del_count;
        self.unique_del_bases += other.unique_del_bases;
        self.unique_ins_count += other.unique_ins_count;
        self.unique_ins_bases += other.unique_ins_bases;
        self.splices_total += other.splices_total;
        self.splices_annotated += other.splices_annotated;
        self.splices_gtag += other.splices_gtag;
        self.splices_gcag += other.splices_gcag;
        self.splices_atac += other.splices_atac;
        self.splices_noncan += other.splices_noncan;
        self.multi_reads += other.multi_reads;
        self.too_many_loci_reads += other.too_many_loci_reads;
        self.unmapped_mismatches += other.unmapped_mismatches;
        self.unmapped_short += other.unmapped_short;
        self.unmapped_other += other.unmapped_other;
    }
}

/// Thread-local / merged accumulator for SJ, GeneCounts, and RunStats.
#[derive(Clone, Debug)]
pub struct ChunkAccum {
    pub stats: RunStats,
    pub sjs: HashMap<(u32, u32, u32), SjStats>,
    pub gene_counts: Vec<[u64; 3]>,
    pub n_unmapped: [u64; 3],
    pub n_multimapping: [u64; 3],
    pub n_nofeature: [u64; 3],
    pub n_ambiguous: [u64; 3],
}

impl ChunkAccum {
    pub fn new(n_genes: usize) -> Self {
        Self {
            stats: RunStats::default(),
            sjs: HashMap::new(),
            gene_counts: vec![[0u64; 3]; n_genes],
            n_unmapped: [0; 3],
            n_multimapping: [0; 3],
            n_nofeature: [0; 3],
            n_ambiguous: [0; 3],
        }
    }

    pub fn merge(&mut self, other: ChunkAccum) {
        self.stats.merge(&other.stats);
        for (k, v) in other.sjs {
            let e = self.sjs.entry(k).or_insert(SjStats {
                strand: v.strand,
                motif: v.motif,
                annotated: v.annotated,
                unique_reads: 0,
                multimap_reads: 0,
                max_overhang: 0,
            });
            e.unique_reads += v.unique_reads;
            e.multimap_reads += v.multimap_reads;
            if v.max_overhang > e.max_overhang {
                e.max_overhang = v.max_overhang;
            }
            if v.annotated {
                e.annotated = true;
            }
        }
        for i in 0..3 {
            self.n_unmapped[i] += other.n_unmapped[i];
            self.n_multimapping[i] += other.n_multimapping[i];
            self.n_nofeature[i] += other.n_nofeature[i];
            self.n_ambiguous[i] += other.n_ambiguous[i];
        }
        for (dst, src) in self.gene_counts.iter_mut().zip(other.gene_counts.iter()) {
            dst[0] += src[0];
            dst[1] += src[1];
            dst[2] += src[2];
        }
    }

    pub fn record_read(
        &mut self,
        idx: &GenomeIndex,
        cfg: &Config,
        read_total_len: u64,
        res: &ReadResult,
    ) {
        self.stats.input_reads += 1;
        self.stats.total_input_bases += read_total_len;

        if res.hits.is_empty() {
            match res.unmapped.unwrap_or(UnmappedReason::Other) {
                UnmappedReason::TooManyLoci => {
                    self.stats.too_many_loci_reads += 1;
                    if cfg.quant_gene_counts {
                        for i in 0..3 {
                            self.n_multimapping[i] += 1;
                        }
                    }
                }
                UnmappedReason::TooManyMismatches => {
                    self.stats.unmapped_mismatches += 1;
                    if cfg.quant_gene_counts {
                        for i in 0..3 {
                            self.n_unmapped[i] += 1;
                        }
                    }
                }
                UnmappedReason::TooShort => {
                    self.stats.unmapped_short += 1;
                    if cfg.quant_gene_counts {
                        for i in 0..3 {
                            self.n_unmapped[i] += 1;
                        }
                    }
                }
                UnmappedReason::Other => {
                    self.stats.unmapped_other += 1;
                    if cfg.quant_gene_counts {
                        for i in 0..3 {
                            self.n_unmapped[i] += 1;
                        }
                    }
                }
            }
            return;
        }

        let nh = res.hits.len();
        let is_unique = nh == 1;

        if is_unique {
            let h = &res.hits[0];
            self.stats.unique_reads += 1;
            self.record_unique_mate_stats(&h.mate1);
            if let Some(m2) = &h.mate2 {
                self.record_unique_mate_stats(m2);
            }
            if cfg.quant_gene_counts && !idx.genes.is_empty() {
                self.record_gene_count(idx, h);
            }
        } else {
            self.stats.multi_reads += 1;
            if cfg.quant_gene_counts {
                for i in 0..3 {
                    self.n_multimapping[i] += 1;
                }
            }
        }

        // Record splice junctions (deduplicated per read across mates, per locus)
        if !cfg.out_sj_filter_reads_unique_only || is_unique {
            for h in &res.hits {
                let mut seen_stack = [(0u32, 0u32, 0u32); 8];
                let mut seen_len = 0usize;
                let mut seen_overflow: Vec<(u32, u32, u32)> = Vec::new();
                for sj in h
                    .mate1
                    .sjs
                    .iter()
                    .chain(h.mate2.iter().flat_map(|m| m.sjs.iter()))
                {
                    let key = (sj.chr_idx, sj.start, sj.end);
                    if seen_stack[..seen_len].contains(&key)
                        || (!seen_overflow.is_empty() && seen_overflow.contains(&key))
                    {
                        continue;
                    }
                    if seen_len < seen_stack.len() {
                        seen_stack[seen_len] = key;
                        seen_len += 1;
                    } else {
                        seen_overflow.push(key);
                    }
                    let e = self.sjs.entry(key).or_insert(SjStats {
                        strand: sj.strand,
                        motif: sj.motif,
                        annotated: sj.annotated,
                        unique_reads: 0,
                        multimap_reads: 0,
                        max_overhang: 0,
                    });
                    if is_unique {
                        e.unique_reads += 1;
                    } else {
                        e.multimap_reads += 1;
                    }
                    if sj.overhang > e.max_overhang {
                        e.max_overhang = sj.overhang;
                    }
                    if sj.annotated {
                        e.annotated = true;
                    }
                }
            }
        }
    }

    fn record_unique_mate_stats(&mut self, m: &MateAlign) {
        self.stats.unique_mapped_bases += m.mapped_len as u64;
        self.stats.unique_mismatches += m.mismatches as u64;
        self.stats.unique_del_count += m.del_count as u64;
        self.stats.unique_del_bases += m.del_bases as u64;
        self.stats.unique_ins_count += m.ins_count as u64;
        self.stats.unique_ins_bases += m.ins_bases as u64;
        for sj in &m.sjs {
            self.stats.splices_total += 1;
            if sj.annotated {
                self.stats.splices_annotated += 1;
            }
            match sj.motif {
                1 | 2 => self.stats.splices_gtag += 1,
                3 | 4 => self.stats.splices_gcag += 1,
                5 | 6 => self.stats.splices_atac += 1,
                _ => self.stats.splices_noncan += 1,
            }
        }
    }

    fn record_gene_count(&mut self, idx: &GenomeIndex, hit: &AlignmentHit) {
        let chr_idx = hit.mate1.chr_idx as usize;
        let exons = &idx.chr_gene_exons[chr_idx];
        if exons.is_empty() {
            for i in 0..3 {
                self.n_nofeature[i] += 1;
            }
            return;
        }

        // Collect unique overlapping genes across all aligned blocks of mate1 (and mate2 if PE)
        let max_ends = &idx.chr_gene_max_end[chr_idx];
        let mut hg_stack = [0u32; 8];
        let mut hg_len = 0usize;
        let mut hg_overflow: Vec<u32> = Vec::new();
        for &(bs, be) in hit
            .mate1
            .blocks
            .iter()
            .chain(hit.mate2.iter().flat_map(|m| m.blocks.iter()))
        {
            let end_idx = exons.partition_point(|&(es, _, _)| es < be);
            let mut k = end_idx;
            while k > 0 {
                k -= 1;
                if max_ends[k] <= bs {
                    break;
                }
                let (_es, ee, gidx) = exons[k];
                if ee > bs
                    && !hg_stack[..hg_len].contains(&gidx)
                    && (hg_overflow.is_empty() || !hg_overflow.contains(&gidx))
                {
                    if hg_len < hg_stack.len() {
                        hg_stack[hg_len] = gidx;
                        hg_len += 1;
                    } else {
                        hg_overflow.push(gidx);
                    }
                }
            }
        }
        let total_hg = hg_len + hg_overflow.len();

        // Column 0: unstranded
        match total_hg {
            0 => self.n_nofeature[0] += 1,
            1 => self.gene_counts[hg_stack[0] as usize][0] += 1,
            _ => self.n_ambiguous[0] += 1,
        }

        // Column 1: 1st strand (same strand as mate1); Column 2: 2nd strand (opposite strand)
        let m1_strand = if hit.mate1.is_rev { 2u8 } else { 1u8 };
        let opp_strand = if m1_strand == 1 { 2u8 } else { 1u8 };

        let mut s1_hit: Option<u32> = None;
        let mut s1_cnt = 0usize;
        let mut s2_hit: Option<u32> = None;
        let mut s2_cnt = 0usize;

        for &g in hg_stack[..hg_len].iter().chain(hg_overflow.iter()) {
            let gs = idx.genes[g as usize].strand;
            if gs == m1_strand {
                s1_hit = Some(g);
                s1_cnt += 1;
            }
            if gs == opp_strand {
                s2_hit = Some(g);
                s2_cnt += 1;
            }
        }

        match s1_cnt {
            0 => self.n_nofeature[1] += 1,
            1 => self.gene_counts[s1_hit.unwrap() as usize][1] += 1,
            _ => self.n_ambiguous[1] += 1,
        }
        match s2_cnt {
            0 => self.n_nofeature[2] += 1,
            1 => self.gene_counts[s2_hit.unwrap() as usize][2] += 1,
            _ => self.n_ambiguous[2] += 1,
        }
    }

    /// Filter splice junctions per STAR's `outSJfilter*` rules and return sorted passing list.
    pub fn filtered_sjs(&self, cfg: &Config) -> Vec<((u32, u32, u32), SjStats)> {
        let mut list: Vec<((u32, u32, u32), SjStats)> = self
            .sjs
            .iter()
            .filter_map(|(&k, &st)| {
                let total = st.unique_reads + st.multimap_reads;
                if total == 0 {
                    return None;
                }
                if !st.annotated {
                    let cat = motif_category(st.motif);
                    let min_ov = cfg.out_sj_filter_overhang_min[cat];
                    let min_u = cfg.out_sj_filter_count_unique_min[cat];
                    let min_t = cfg.out_sj_filter_count_total_min[cat];
                    if min_ov < 0 || min_u < 0 || min_t < 0 {
                        return None;
                    }
                    if (st.max_overhang as i32) < min_ov {
                        return None;
                    }
                    if (st.unique_reads as i32) < min_u && (total as i32) < min_t {
                        return None;
                    }
                    let intron_len = k.2.saturating_sub(k.1);
                    if !cfg.out_sj_filter_intron_max_vs_read_n.is_empty() {
                        let ridx = (total as usize).saturating_sub(1);
                        if ridx < cfg.out_sj_filter_intron_max_vs_read_n.len()
                            && intron_len > cfg.out_sj_filter_intron_max_vs_read_n[ridx]
                        {
                            return None;
                        }
                    }
                }
                Some((k, st))
            })
            .collect();
        list.sort_unstable_by_key(|&(k, _)| k);
        list
    }

    pub fn pass1_novel_sjs(&self, cfg: &Config) -> Vec<AnnotatedSj> {
        self.filtered_sjs(cfg)
            .into_iter()
            .map(|((chr_idx, start, end), st)| AnnotatedSj {
                chr_idx,
                start,
                end,
                strand: st.strand,
            })
            .collect()
    }

    pub fn write_sj_out_tab(&self, idx: &GenomeIndex, cfg: &Config, path: &Path) -> Result<(), String> {
        let f = File::create(path)
            .map_err(|e| format!("failed to create '{}': {e}", path.display()))?;
        let mut w = BufWriter::new(f);
        for ((chr_idx, start0, end0), st) in self.filtered_sjs(cfg) {
            let chr_name = &idx.chroms[chr_idx as usize].name;
            writeln!(
                w,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                chr_name,
                start0 + 1, // 1-based inclusive intron start
                end0,       // 1-based inclusive intron end
                st.strand,
                st.motif,
                if st.annotated { 1 } else { 0 },
                st.unique_reads,
                st.multimap_reads,
                st.max_overhang
            )
            .map_err(|e| format!("failed to write '{}': {e}", path.display()))?;
        }
        w.flush()
            .map_err(|e| format!("failed to flush '{}': {e}", path.display()))
    }

    pub fn write_reads_per_gene(&self, idx: &GenomeIndex, path: &Path) -> Result<(), String> {
        let f = File::create(path)
            .map_err(|e| format!("failed to create '{}': {e}", path.display()))?;
        let mut w = BufWriter::new(f);
        writeln!(
            w,
            "N_unmapped\t{}\t{}\t{}",
            self.n_unmapped[0], self.n_unmapped[1], self.n_unmapped[2]
        )
        .map_err(|e| format!("write error: {e}"))?;
        writeln!(
            w,
            "N_multimapping\t{}\t{}\t{}",
            self.n_multimapping[0], self.n_multimapping[1], self.n_multimapping[2]
        )
        .map_err(|e| format!("write error: {e}"))?;
        writeln!(
            w,
            "N_noFeature\t{}\t{}\t{}",
            self.n_nofeature[0], self.n_nofeature[1], self.n_nofeature[2]
        )
        .map_err(|e| format!("write error: {e}"))?;
        writeln!(
            w,
            "N_ambiguous\t{}\t{}\t{}",
            self.n_ambiguous[0], self.n_ambiguous[1], self.n_ambiguous[2]
        )
        .map_err(|e| format!("write error: {e}"))?;
        for (i, gm) in idx.genes.iter().enumerate() {
            let c = self.gene_counts[i];
            writeln!(w, "{}\t{}\t{}\t{}", gm.gene_id, c[0], c[1], c[2])
                .map_err(|e| format!("write error: {e}"))?;
        }
        w.flush()
            .map_err(|e| format!("failed to flush '{}': {e}", path.display()))
    }

    pub fn write_log_final(
        &self,
        path: &Path,
        start_stamp: &str,
        map_stamp: &str,
        end_stamp: &str,
        map_secs: f64,
    ) -> Result<(), String> {
        let st = &self.stats;
        let n_in = st.input_reads.max(1) as f64;
        let avg_in_len = if st.input_reads > 0 {
            st.total_input_bases / st.input_reads
        } else {
            0
        };
        let uniq_pct = 100.0 * (st.unique_reads as f64) / n_in;
        let avg_map_len = if st.unique_reads > 0 {
            (st.unique_mapped_bases as f64) / (st.unique_reads as f64)
        } else {
            0.0
        };
        let mapped_denom = st.unique_mapped_bases.max(1) as f64;
        let mm_rate = 100.0 * (st.unique_mismatches as f64) / mapped_denom;
        let del_rate = 100.0 * (st.unique_del_bases as f64) / mapped_denom;
        let del_avg = if st.unique_del_count > 0 {
            (st.unique_del_bases as f64) / (st.unique_del_count as f64)
        } else {
            0.0
        };
        let ins_rate = 100.0 * (st.unique_ins_bases as f64) / mapped_denom;
        let ins_avg = if st.unique_ins_count > 0 {
            (st.unique_ins_bases as f64) / (st.unique_ins_count as f64)
        } else {
            0.0
        };
        let multi_pct = 100.0 * (st.multi_reads as f64) / n_in;
        let too_many_pct = 100.0 * (st.too_many_loci_reads as f64) / n_in;
        let unm_mm_pct = 100.0 * (st.unmapped_mismatches as f64) / n_in;
        let unm_sh_pct = 100.0 * (st.unmapped_short as f64) / n_in;
        let unm_ot_pct = 100.0 * (st.unmapped_other as f64) / n_in;
        let speed_mrh = if map_secs > 1e-6 {
            (st.input_reads as f64 / 1_000_000.0) / (map_secs / 3600.0)
        } else {
            0.0
        };

        let content = format!(
            "                                 Started job on |\t{start_stamp}\n\
                                 Started mapping on |\t{map_stamp}\n\
                                        Finished on |\t{end_stamp}\n\
           Mapping speed, Million of reads per hour |\t{speed_mrh:.2}\n\
             \n\
                              Number of input reads |\t{}\n\
                          Average input read length |\t{avg_in_len}\n\
                                        UNIQUE READS:\n\
                       Uniquely mapped reads number |\t{}\n\
                            Uniquely mapped reads % |\t{uniq_pct:.2}%\n\
                              Average mapped length |\t{avg_map_len:.2}\n\
                           Number of splices: Total |\t{}\n\
                Number of splices: Annotated (sjdb) |\t{}\n\
                           Number of splices: GT/AG |\t{}\n\
                           Number of splices: GC/AG |\t{}\n\
                           Number of splices: AT/AC |\t{}\n\
                   Number of splices: Non-canonical |\t{}\n\
                          Mismatch rate per base, % |\t{mm_rate:.2}%\n\
                             Deletion rate per base |\t{del_rate:.2}%\n\
                            Deletion average length |\t{del_avg:.2}\n\
                            Insertion rate per base |\t{ins_rate:.2}%\n\
                           Insertion average length |\t{ins_avg:.2}\n\
                                 MULTI-MAPPING READS:\n\
            Number of reads mapped to multiple loci |\t{}\n\
                 % of reads mapped to multiple loci |\t{multi_pct:.2}%\n\
            Number of reads mapped to too many loci |\t{}\n\
                 % of reads mapped to too many loci |\t{too_many_pct:.2}%\n\
                                      UNMAPPED READS:\n\
      Number of reads unmapped: too many mismatches |\t{}\n\
           % of reads unmapped: too many mismatches |\t{unm_mm_pct:.2}%\n\
                Number of reads unmapped: too short |\t{}\n\
                     % of reads unmapped: too short |\t{unm_sh_pct:.2}%\n\
                    Number of reads unmapped: other |\t{}\n\
                         % of reads unmapped: other |\t{unm_ot_pct:.2}%\n\
                                      CHIMERIC READS:\n\
                           Number of chimeric reads |\t0\n\
                                % of chimeric reads |\t0.00%\n",
            st.input_reads,
            st.unique_reads,
            st.splices_total,
            st.splices_annotated,
            st.splices_gtag,
            st.splices_gcag,
            st.splices_atac,
            st.splices_noncan,
            st.multi_reads,
            st.too_many_loci_reads,
            st.unmapped_mismatches,
            st.unmapped_short,
            st.unmapped_other
        );
        std::fs::write(path, content)
            .map_err(|e| format!("failed to write '{}': {e}", path.display()))
    }
}
