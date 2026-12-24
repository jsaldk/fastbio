//! `mpileup2snp`, `mpileup2indel`, `mpileup2cns`, `pileup2snp`, `pileup2indel`, `pileup2cns`
//! deterministic multi-threaded CPU SIMD & optional batched GPU calling engine.

use std::fmt::Write as FmtWrite;
use std::io::{self, Write};
use std::sync::Arc;
use std::thread;

use crate::gpu::{CudaBackend, VsGpuSampleDesc, VsGpuSampleOut};
use crate::mmap;
use crate::pileup::{self, AlleleKind, BestVariant, SampleTally};
use crate::simd;
use crate::stats;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallMode {
    Mpileup2Snp,
    Mpileup2Indel,
    Mpileup2Cns,
    Pileup2Snp,
    Pileup2Indel,
    Pileup2Cns,
}

impl CallMode {
    pub fn is_mpileup(self) -> bool {
        matches!(
            self,
            CallMode::Mpileup2Snp | CallMode::Mpileup2Indel | CallMode::Mpileup2Cns
        )
    }
}

#[derive(Clone, Debug)]
pub struct CallConfig {
    pub mode: CallMode,
    pub min_coverage: u32,
    pub min_reads2: u32,
    pub min_avg_qual: u8,
    pub min_var_freq: f64,
    pub min_freq_for_hom: f64,
    pub p_value: f64,
    pub p_value_explicit: bool,
    pub strand_filter: bool,
    pub output_vcf: bool,
    pub variants_only: bool,
    pub vcf_sample_names: Vec<String>,
    pub threads: usize,
}

impl CallConfig {
    pub fn default_for(mode: CallMode) -> Self {
        match mode {
            CallMode::Mpileup2Snp => Self {
                mode,
                min_coverage: 8,
                min_reads2: 2,
                min_avg_qual: 15,
                min_var_freq: 0.20,
                min_freq_for_hom: 0.75,
                p_value: 0.01,
                p_value_explicit: false,
                strand_filter: true,
                output_vcf: false,
                variants_only: true,
                vcf_sample_names: Vec::new(),
                threads: 1,
            },
            CallMode::Mpileup2Indel => Self {
                mode,
                min_coverage: 8,
                min_reads2: 2,
                min_avg_qual: 15,
                min_var_freq: 0.20,
                min_freq_for_hom: 0.75,
                p_value: 0.01,
                p_value_explicit: false,
                strand_filter: true,
                output_vcf: false,
                variants_only: true,
                vcf_sample_names: Vec::new(),
                threads: 1,
            },
            CallMode::Mpileup2Cns => Self {
                mode,
                min_coverage: 8,
                min_reads2: 2,
                min_avg_qual: 15,
                min_var_freq: 0.20,
                min_freq_for_hom: 0.75,
                p_value: 0.01,
                p_value_explicit: false,
                strand_filter: true,
                output_vcf: false,
                variants_only: false,
                vcf_sample_names: Vec::new(),
                threads: 1,
            },
            CallMode::Pileup2Snp | CallMode::Pileup2Indel => Self {
                mode,
                min_coverage: 8,
                min_reads2: 2,
                min_avg_qual: 15,
                min_var_freq: 0.01,
                min_freq_for_hom: 0.75,
                p_value: 0.99,
                p_value_explicit: false,
                strand_filter: false,
                output_vcf: false,
                variants_only: true,
                vcf_sample_names: Vec::new(),
                threads: 1,
            },
            CallMode::Pileup2Cns => Self {
                mode,
                min_coverage: 8,
                min_reads2: 2,
                min_avg_qual: 15,
                min_var_freq: 0.20,
                min_freq_for_hom: 0.75,
                p_value: 0.01,
                p_value_explicit: true,
                strand_filter: false,
                output_vcf: false,
                variants_only: false,
                vcf_sample_names: Vec::new(),
                threads: 1,
            },
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct CallSummary {
    pub bases_in_file: u64,
    pub var_positions: u64,
    pub snp_positions: u64,
    pub indel_positions: u64,
    pub failed_strand: u64,
    pub reported_positions: u64,
    pub reported_snps: u64,
    pub reported_indels: u64,
}

impl CallSummary {
    fn merge(&mut self, o: &CallSummary) {
        self.bases_in_file += o.bases_in_file;
        self.var_positions += o.var_positions;
        self.snp_positions += o.snp_positions;
        self.indel_positions += o.indel_positions;
        self.failed_strand += o.failed_strand;
        self.reported_positions += o.reported_positions;
        self.reported_snps += o.reported_snps;
        self.reported_indels += o.reported_indels;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SampleCallState {
    NotCalled,
    Ref,
    Het,
    Hom,
}

struct EvaluatedSample {
    state: SampleCallState,
    raw_depth: u32,
    qual_depth: u32,
    bv: BestVariant,
    /// `None` when skipped during evaluation (guaranteed non-variant); computed lazily only if emitted.
    pval: Option<f64>,
}

struct CallerScratch {
    called_alleles: Vec<AlleleKind>,
    evals: Vec<EvaluatedSample>,
}

impl CallerScratch {
    fn with_capacity(n_samples: usize) -> Self {
        Self {
            called_alleles: Vec::with_capacity(4),
            evals: Vec::with_capacity(n_samples),
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.called_alleles.clear();
        self.evals.clear();
    }
}

#[inline]
fn write_sample_cons(out: &mut String, state: SampleCallState, ref_up: u8, allele: &AlleleKind) {
    match state {
        SampleCallState::NotCalled => out.push('N'),
        SampleCallState::Ref => out.push(ref_up as char),
        SampleCallState::Het => match allele {
            AlleleKind::Snp(alt) => out.push(stats::iupac_code(ref_up, *alt) as char),
            AlleleKind::Indel(is_del, seq) => {
                out.push_str("*/");
                out.push(if *is_del { '-' } else { '+' });
                for &c in seq {
                    out.push(c as char);
                }
            }
            AlleleKind::None => out.push(ref_up as char),
        },
        SampleCallState::Hom => match allele {
            AlleleKind::Snp(alt) => out.push(*alt as char),
            AlleleKind::Indel(is_del, seq) => {
                let sign = if *is_del { '-' } else { '+' };
                out.push(sign);
                for &c in seq {
                    out.push(c as char);
                }
                out.push('/');
                out.push(sign);
                for &c in seq {
                    out.push(c as char);
                }
            }
            AlleleKind::None => out.push(ref_up as char),
        },
    }
}

fn evaluate_sample_against_allele(
    tally: &SampleTally,
    target_allele: &AlleleKind,
    cfg: &CallConfig,
) -> EvaluatedSample {
    if tally.qual_depth < cfg.min_coverage {
        return EvaluatedSample {
            state: SampleCallState::NotCalled,
            raw_depth: tally.raw_depth,
            qual_depth: tally.qual_depth,
            bv: tally.stats_for_allele(&AlleleKind::None),
            pval: Some(1.0),
        };
    }

    let bv = if *target_allele == AlleleKind::None {
        tally.best_variant()
    } else {
        tally.stats_for_allele(target_allele)
    };

    if bv.allele == AlleleKind::None || bv.reads2 < cfg.min_reads2 || bv.freq < cfg.min_var_freq {
        return EvaluatedSample {
            state: SampleCallState::Ref,
            raw_depth: tally.raw_depth,
            qual_depth: tally.qual_depth,
            pval: if bv.reads2 == 0 { Some(1.0) } else { None },
            bv,
        };
    }

    let pval = if tally.indels.is_empty() && *target_allele == AlleleKind::None {
        if let Some(gp) = tally.gpu_best_var_pval {
            gp
        } else {
            simd::fisher_var_pval(bv.reads1, bv.reads2)
        }
    } else {
        simd::fisher_var_pval(bv.reads1, bv.reads2)
    };

    if pval > cfg.p_value {
        return EvaluatedSample {
            state: SampleCallState::Ref,
            raw_depth: tally.raw_depth,
            qual_depth: tally.qual_depth,
            bv,
            pval: Some(pval),
        };
    }

    let is_hom = bv.freq >= cfg.min_freq_for_hom;
    EvaluatedSample {
        state: if is_hom {
            SampleCallState::Hom
        } else {
            SampleCallState::Het
        },
        raw_depth: tally.raw_depth,
        qual_depth: tally.qual_depth,
        bv,
        pval: Some(pval),
    }
}

fn format_vcf_ref_alt(ref_base: u8, allele: &AlleleKind) -> (String, String) {
    let r = (ref_base.to_ascii_uppercase() as char).to_string();
    match allele {
        AlleleKind::None => (r, ".".to_string()),
        AlleleKind::Snp(b) => (r, (*b as char).to_string()),
        AlleleKind::Indel(false, seq) => {
            let mut alt = r.clone();
            for &c in seq {
                alt.push(c as char);
            }
            (r, alt)
        }
        AlleleKind::Indel(true, seq) => {
            let mut vref = r.clone();
            for &c in seq {
                vref.push(c as char);
            }
            (vref, r)
        }
    }
}

/// Process a single mpileup locus given already-parsed sample tallies.
#[allow(clippy::too_many_arguments)]
fn call_mpileup_locus(
    chrom: &str,
    pos: u32,
    ref_base: u8,
    tallies: &[SampleTally],
    cfg: &CallConfig,
    scratch: &mut CallerScratch,
    out: &mut String,
    summary: &mut CallSummary,
) {
    summary.bases_in_file += 1;
    let ref_up = ref_base.to_ascii_uppercase();
    let n_samples = tallies.len();

    scratch.clear();
    let mut site_allele = AlleleKind::None;
    let mut best_site_var_reads = 0u32;

    for t in tallies {
        let ev = evaluate_sample_against_allele(t, &AlleleKind::None, cfg);
        if matches!(ev.state, SampleCallState::Het | SampleCallState::Hom) {
            if !scratch.called_alleles.contains(&ev.bv.allele) {
                scratch.called_alleles.push(ev.bv.allele.clone());
            }
            if ev.bv.reads2 > best_site_var_reads {
                best_site_var_reads = ev.bv.reads2;
                site_allele = ev.bv.allele.clone();
            }
        }
        scratch.evals.push(ev);
    }

    let called_alleles = &scratch.called_alleles;
    let evals = &scratch.evals;

    let mut samples_ref = 0u32;
    let mut samples_het = 0u32;
    let mut samples_hom = 0u32;
    let mut samples_nc = 0u32;
    let mut pool_cov = 0u32;
    let mut pool_r1 = 0u32;
    let mut pool_r2 = 0u32;
    // Strand filter pools only variant-called samples (matching VarScan 2.3.7 probe Chr1:50-52!)
    let mut sf_r1_plus = 0u32;
    let mut sf_r1_minus = 0u32;
    let mut sf_r2_plus = 0u32;
    let mut sf_r2_minus = 0u32;

    for (i, ev) in evals.iter().enumerate() {
        pool_cov += ev.qual_depth;
        match ev.state {
            SampleCallState::NotCalled => {
                samples_nc += 1;
                let bv_nc = if site_allele != AlleleKind::None {
                    tallies[i].stats_for_allele(&site_allele)
                } else {
                    tallies[i].best_variant()
                };
                pool_r1 += bv_nc.reads1;
                pool_r2 += bv_nc.reads2;
            }
            SampleCallState::Ref => {
                samples_ref += 1;
                pool_r1 += ev.bv.reads1;
                pool_r2 += ev.bv.reads2;
            }
            SampleCallState::Het => {
                samples_het += 1;
                pool_r1 += ev.bv.reads1;
                pool_r2 += ev.bv.reads2;
                sf_r1_plus += ev.bv.reads1_plus;
                sf_r1_minus += ev.bv.reads1_minus;
                sf_r2_plus += ev.bv.reads2_plus;
                sf_r2_minus += ev.bv.reads2_minus;
            }
            SampleCallState::Hom => {
                samples_hom += 1;
                pool_r1 += ev.bv.reads1;
                pool_r2 += ev.bv.reads2;
                sf_r1_plus += ev.bv.reads1_plus;
                sf_r1_minus += ev.bv.reads1_minus;
                sf_r2_plus += ev.bv.reads2_plus;
                sf_r2_minus += ev.bv.reads2_minus;
            }
        }
    }

    let is_variant_pos = samples_het + samples_hom > 0 && site_allele != AlleleKind::None;
    let is_snp = site_allele.is_snp();
    let is_indel = site_allele.is_indel();

    if is_variant_pos {
        summary.var_positions += 1;
        if is_snp {
            summary.snp_positions += 1;
        } else if is_indel {
            summary.indel_positions += 1;
        }
    }

    // Fast early exit before strand filter for non-variant sites
    if !is_variant_pos && (cfg.mode != CallMode::Mpileup2Cns || cfg.variants_only) {
        return;
    }

    let sf = if is_variant_pos {
        stats::evaluate_mpileup_strand_filter(
            sf_r1_plus,
            sf_r1_minus,
            sf_r2_plus,
            sf_r2_minus,
            cfg.strand_filter,
        )
    } else {
        stats::StrandFilterResult {
            passed: true,
            strand_pval: 1.0,
            biased_frac: None,
        }
    };

    if is_variant_pos && !sf.passed {
        summary.failed_strand += 1;
    }

    // Decide whether to emit this position
    let should_emit = match cfg.mode {
        CallMode::Mpileup2Snp => is_variant_pos && is_snp && sf.passed,
        CallMode::Mpileup2Indel => is_variant_pos && is_indel && sf.passed,
        CallMode::Mpileup2Cns => {
            if cfg.variants_only {
                is_variant_pos && sf.passed
            } else {
                true
            }
        }
        _ => false,
    };

    if !should_emit {
        return;
    }

    if is_variant_pos {
        summary.reported_positions += 1;
        if is_snp {
            summary.reported_snps += 1;
        } else if is_indel {
            summary.reported_indels += 1;
        }
    }

    if cfg.output_vcf {
        let (vref, valt) = if called_alleles.len() <= 1 {
            format_vcf_ref_alt(ref_up, &site_allele)
        } else {
            // Multi-allelic site: format common ref and comma-separated alt list
            let mut max_del_seq: Option<&[u8]> = None;
            for al in called_alleles {
                if let AlleleKind::Indel(true, seq) = al {
                    if max_del_seq.is_none_or(|m| seq.len() > m.len()) {
                        max_del_seq = Some(seq.as_slice());
                    }
                }
            }
            if max_del_seq.is_none() {
                let r = (ref_up as char).to_string();
                let alts: Vec<String> = called_alleles
                    .iter()
                    .map(|al| format_vcf_ref_alt(ref_up, al).1)
                    .collect();
                (r, alts.join(","))
            } else {
                format_vcf_ref_alt(ref_up, &site_allele)
            }
        };
        let filter_str = if !sf.passed { "str10" } else { "PASS" };
        let adp = if n_samples > 0 {
            pool_cov / n_samples as u32
        } else {
            0
        };
        let _ = write!(
            out,
            "{chrom}\t{pos}\t.\t{vref}\t{valt}\t.\t{filter_str}\tADP={adp};WT={samples_ref};HET={samples_het};HOM={samples_hom};NC={samples_nc}\tGT:GQ:SDP:DP:RD:AD:FREQ:PVAL:RBQ:ABQ:RDF:RDR:ADF:ADR"
        );
        for ev in evals {
            match ev.state {
                SampleCallState::NotCalled => {
                    let _ = write!(out, "\t./.:.:{}", ev.qual_depth);
                }
                _ => {
                    let pval = ev.pval.unwrap_or_else(|| {
                        if ev.bv.reads2 == 0 {
                            1.0
                        } else {
                            simd::fisher_var_pval(ev.bv.reads1, ev.bv.reads2)
                        }
                    });
                    let gq = if ev.state == SampleCallState::Ref {
                        stats::wt_gq(ev.bv.reads1, ev.bv.reads2)
                    } else {
                        stats::phred_from_pval(pval)
                    };
                    let alt_idx = called_alleles
                        .iter()
                        .position(|a| a == &ev.bv.allele)
                        .map(|p| p + 1)
                        .unwrap_or(1);
                    match ev.state {
                        SampleCallState::Ref => out.push_str("\t0/0:"),
                        SampleCallState::Het => {
                            let _ = write!(out, "\t0/{alt_idx}:");
                        }
                        SampleCallState::Hom => {
                            let _ = write!(out, "\t{alt_idx}/{alt_idx}:");
                        }
                        SampleCallState::NotCalled => out.push_str("\t./.:"),
                    }
                    let _ = write!(
                        out,
                        "{gq}:{}:{}:{}:{}:",
                        ev.raw_depth, ev.qual_depth, ev.bv.reads1, ev.bv.reads2,
                    );
                    stats::write_pct(out, ev.bv.freq);
                    out.push(':');
                    stats::write_sci(out, pval);
                    let _ = write!(
                        out,
                        ":{}:{}:{}:{}:{}:{}",
                        ev.bv.avg_qual1,
                        ev.bv.avg_qual2,
                        ev.bv.reads1_plus,
                        ev.bv.reads1_minus,
                        ev.bv.reads2_plus,
                        ev.bv.reads2_minus,
                    );
                }
            }
        }
        out.push('\n');
    } else {
        // Tabular VarScan mpileup2* format
        let _ = write!(out, "{chrom}\t{pos}\t{}\t", ref_up as char);
        if is_variant_pos {
            match &site_allele {
                AlleleKind::None => out.push('.'),
                AlleleKind::Snp(b) => out.push(*b as char),
                AlleleKind::Indel(is_del, seq) => {
                    out.push(if *is_del { '-' } else { '+' });
                    for &c in seq {
                        out.push(c as char);
                    }
                }
            }
        } else {
            out.push('.');
        }
        out.push('\t');

        if samples_nc == n_samples as u32 {
            let _ = write!(out, "N:{pool_cov}:-:-:-:-");
        } else {
            let denom = if n_samples > 1 {
                pool_r1 + pool_r2
            } else {
                pool_cov.max(pool_r1 + pool_r2)
            };
            let pool_freq = if denom > 0 {
                (pool_r2 as f64) / (denom as f64)
            } else {
                0.0
            };
            let pool_pval = if pool_r2 == 0 {
                1.0
            } else {
                simd::fisher_var_pval(pool_r1, pool_r2)
            };
            let pool_is_var = is_variant_pos
                && pool_r2 >= cfg.min_reads2
                && pool_freq >= cfg.min_var_freq
                && pool_pval <= cfg.p_value;
            let pool_state = if !pool_is_var {
                SampleCallState::Ref
            } else if pool_freq >= cfg.min_freq_for_hom {
                SampleCallState::Hom
            } else {
                SampleCallState::Het
            };
            write_sample_cons(out, pool_state, ref_up, &site_allele);
            let _ = write!(out, ":{pool_cov}:{pool_r1}:{pool_r2}:");
            stats::write_pct(out, pool_freq);
            out.push(':');
            stats::write_sci(out, pool_pval);
        }
        out.push('\t');

        if !sf.passed {
            let _ = write!(
                out,
                "Fail:{sf_r1_plus}:{sf_r1_minus}:{sf_r2_plus}:{sf_r2_minus}:"
            );
            stats::write_sci(out, sf.strand_pval);
        } else if let Some(frac) = sf.biased_frac {
            let _ = write!(
                out,
                "Pass:{}:{sf_r1_plus}:{sf_r1_minus}:{sf_r2_plus}:{sf_r2_minus}:",
                stats::format_java_double(frac),
            );
            stats::write_sci(out, sf.strand_pval);
        } else {
            let _ = write!(
                out,
                "Pass:{sf_r1_plus}:{sf_r1_minus}:{sf_r2_plus}:{sf_r2_minus}:"
            );
            stats::write_sci(out, sf.strand_pval);
        }

        let _ = write!(
            out,
            "\t{samples_ref}\t{samples_het}\t{samples_hom}\t{samples_nc}\t"
        );

        for (i, ev) in evals.iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            if ev.state == SampleCallState::NotCalled {
                let _ = write!(out, "N:{}:-:-:-:-", ev.qual_depth);
            } else {
                let pval = ev.pval.unwrap_or_else(|| {
                    if ev.bv.reads2 == 0 {
                        1.0
                    } else {
                        simd::fisher_var_pval(ev.bv.reads1, ev.bv.reads2)
                    }
                });
                write_sample_cons(out, ev.state, ref_up, &ev.bv.allele);
                let _ = write!(
                    out,
                    ":{}:{}:{}:",
                    ev.qual_depth, ev.bv.reads1, ev.bv.reads2,
                );
                stats::write_pct(out, ev.bv.freq);
                out.push(':');
                stats::write_sci(out, pval);
            }
        }
        out.push('\n');
    }
}

/// Process a single `pileup2snp`/`pileup2indel`/`pileup2cns` locus.
fn call_pileup_locus(
    chrom: &str,
    pos: u32,
    ref_base: u8,
    tally: &SampleTally,
    cfg: &CallConfig,
    out: &mut String,
    summary: &mut CallSummary,
) {
    summary.bases_in_file += 1;
    let ref_up = ref_base.to_ascii_uppercase();
    if tally.qual_depth < cfg.min_coverage {
        return;
    }

    let emit_row = |bv: &BestVariant, cons: &str, pval: f64, var_allele_str: &str, out: &mut String| {
        let s1 = (bv.reads1_plus > 0) as u32 + (bv.reads1_minus > 0) as u32;
        let s2 = (bv.reads2_plus > 0) as u32 + (bv.reads2_minus > 0) as u32;
        let mq1 = if bv.reads1 > 0 { 1 } else { 0 };
        let mq2 = if bv.reads2 > 0 { 1 } else { 0 };
        let pval_str = if !cfg.p_value_explicit
            && matches!(cfg.mode, CallMode::Pileup2Snp | CallMode::Pileup2Indel)
        {
            "0.98".to_string()
        } else {
            stats::format_java_double(pval)
        };
        let _ = writeln!(
            out,
            "{chrom}\t{pos}\t{}\t{cons}\t{}\t{}\t{}\t{s1}\t{s2}\t{}\t{}\t{pval_str}\t{mq1}\t{mq2}\t{}\t{}\t{}\t{}\t{var_allele_str}",
            ref_up as char,
            bv.reads1,
            bv.reads2,
            stats::format_pct(bv.freq),
            bv.avg_qual1,
            bv.avg_qual2,
            bv.reads1_plus,
            bv.reads1_minus,
            bv.reads2_plus,
            bv.reads2_minus,
        );
    };

    match cfg.mode {
        CallMode::Pileup2Snp => {
            let best = tally.best_variant();
            let cands = tally.all_snp_alleles(cfg.min_reads2);
            for cand in &cands {
                if cand.freq < cfg.min_var_freq {
                    continue;
                }
                let pval = if cfg.p_value_explicit {
                    simd::fisher_var_pval(cand.reads1, cand.reads2)
                } else {
                    0.98
                };
                if pval > cfg.p_value {
                    continue;
                }
                let alt = match cand.allele {
                    AlleleKind::Snp(b) => b,
                    _ => continue,
                };
                let cons = if cand.freq >= cfg.min_freq_for_hom {
                    (alt as char).to_string()
                } else {
                    (stats::iupac_code(ref_up, alt) as char).to_string()
                };
                // VarScan 2.3.7 pileup2snp reports primary best variant's counts/allele for secondary lines too
                let report_bv = if best.allele.is_snp() { &best } else { cand };
                let var_s = report_bv.allele.format_var();
                let rp = if cfg.p_value_explicit {
                    simd::fisher_var_pval(report_bv.reads1, report_bv.reads2)
                } else {
                    0.98
                };
                emit_row(report_bv, &cons, rp, &var_s, out);
                summary.reported_positions += 1;
                summary.reported_snps += 1;
            }
        }
        CallMode::Pileup2Indel => {
            let cands = tally.all_indel_alleles(cfg.min_reads2);
            for cand in &cands {
                if cand.freq < cfg.min_var_freq {
                    continue;
                }
                let pval = if cfg.p_value_explicit {
                    simd::fisher_var_pval(cand.reads1, cand.reads2)
                } else {
                    0.98
                };
                if pval > cfg.p_value {
                    continue;
                }
                let vs = cand.allele.format_var();
                let cons = if cand.freq >= cfg.min_freq_for_hom {
                    format!("{vs}/{vs}")
                } else {
                    format!("*/{vs}")
                };
                emit_row(cand, &cons, pval, &vs, out);
                summary.reported_positions += 1;
                summary.reported_indels += 1;
            }
        }
        CallMode::Pileup2Cns => {
            let bv = tally.best_variant();
            let pval = if bv.reads2 == 0 {
                1.0
            } else {
                simd::fisher_var_pval(bv.reads1, bv.reads2)
            };
            let is_var = bv.allele != AlleleKind::None
                && bv.reads2 >= cfg.min_reads2
                && bv.freq >= cfg.min_var_freq
                && pval <= cfg.p_value;
            if cfg.variants_only && !is_var {
                return;
            }
            let cons = if !is_var {
                (ref_up as char).to_string()
            } else {
                let is_hom = bv.freq >= cfg.min_freq_for_hom;
                match &bv.allele {
                    AlleleKind::Snp(alt) => {
                        if is_hom {
                            (*alt as char).to_string()
                        } else {
                            (stats::iupac_code(ref_up, *alt) as char).to_string()
                        }
                    }
                    AlleleKind::Indel(is_del, seq) => {
                        let vs = AlleleKind::Indel(*is_del, seq.clone()).format_var();
                        if is_hom {
                            format!("{vs}/{vs}")
                        } else {
                            format!("*/{vs}")
                        }
                    }
                    AlleleKind::None => (ref_up as char).to_string(),
                }
            };
            let var_s = if bv.reads2 > 0 {
                bv.allele.format_var()
            } else {
                String::new()
            };
            emit_row(&bv, &cons, pval, &var_s, out);
            if is_var {
                summary.reported_positions += 1;
            }
        }
        _ => {}
    }
}

fn detect_num_samples(data: &[u8]) -> Result<usize, String> {
    for raw_line in data.split(|&b| b == b'\n') {
        let line = pileup::trim_line(raw_line);
        if line.is_empty() {
            continue;
        }
        let mut cols = Vec::with_capacity(16);
        pileup::split_tabs(line, &mut cols);
        if cols.len() >= 6 && (cols.len() - 3) % 3 == 0 {
            return Ok((cols.len() - 3) / 3);
        }
        if cols.len() == 10 {
            return Ok(1);
        }
        return Err(format!(
            "malformed pileup/mpileup line: expected 6+3k or 10 tab-separated columns, found {}",
            cols.len()
        ));
    }
    Ok(1)
}

fn write_header<W: Write>(w: &mut W, cfg: &CallConfig, n_samples: usize) -> io::Result<()> {
    if cfg.mode.is_mpileup() {
        if cfg.output_vcf {
            writeln!(w, "##fileformat=VCFv4.1")?;
            writeln!(w, "##source=VarScan2")?;
            writeln!(
                w,
                "##INFO=<ID=ADP,Number=1,Type=Integer,Description=\"Average per-sample depth of bases with Phred score >= {}\">",
                cfg.min_avg_qual
            )?;
            writeln!(
                w,
                "##INFO=<ID=WT,Number=1,Type=Integer,Description=\"Number of samples called reference (wild-type)\">"
            )?;
            writeln!(
                w,
                "##INFO=<ID=HET,Number=1,Type=Integer,Description=\"Number of samples called heterozygous-variant\">"
            )?;
            writeln!(
                w,
                "##INFO=<ID=HOM,Number=1,Type=Integer,Description=\"Number of samples called homozygous-variant\">"
            )?;
            writeln!(
                w,
                "##INFO=<ID=NC,Number=1,Type=Integer,Description=\"Number of samples not called\">"
            )?;
            writeln!(
                w,
                "##FILTER=<ID=str10,Description=\"Less than 10% or more than 90% of variant supporting reads on one strand\">"
            )?;
            writeln!(
                w,
                "##FILTER=<ID=indelError,Description=\"Likely artifact due to indel reads at this position\">"
            )?;
            writeln!(w, "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">")?;
            writeln!(w, "##FORMAT=<ID=GQ,Number=1,Type=Integer,Description=\"Genotype Quality\">")?;
            writeln!(
                w,
                "##FORMAT=<ID=SDP,Number=1,Type=Integer,Description=\"Raw Read Depth as reported by SAMtools\">"
            )?;
            writeln!(
                w,
                "##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Quality Read Depth of bases with Phred score >= {}\">",
                cfg.min_avg_qual
            )?;
            writeln!(
                w,
                "##FORMAT=<ID=RD,Number=1,Type=Integer,Description=\"Depth of reference-supporting bases (reads1)\">"
            )?;
            writeln!(
                w,
                "##FORMAT=<ID=AD,Number=1,Type=Integer,Description=\"Depth of variant-supporting bases (reads2)\">"
            )?;
            writeln!(
                w,
                "##FORMAT=<ID=FREQ,Number=1,Type=String,Description=\"Variant allele frequency\">"
            )?;
            writeln!(
                w,
                "##FORMAT=<ID=PVAL,Number=1,Type=String,Description=\"P-value from Fisher's Exact Test\">"
            )?;
            writeln!(
                w,
                "##FORMAT=<ID=RBQ,Number=1,Type=Integer,Description=\"Average quality of reference-supporting bases (qual1)\">"
            )?;
            writeln!(
                w,
                "##FORMAT=<ID=ABQ,Number=1,Type=Integer,Description=\"Average quality of variant-supporting bases (qual2)\">"
            )?;
            writeln!(
                w,
                "##FORMAT=<ID=RDF,Number=1,Type=Integer,Description=\"Depth of reference-supporting bases on forward strand (reads1plus)\">"
            )?;
            writeln!(
                w,
                "##FORMAT=<ID=RDR,Number=1,Type=Integer,Description=\"Depth of reference-supporting bases on reverse strand (reads1minus)\">"
            )?;
            writeln!(
                w,
                "##FORMAT=<ID=ADF,Number=1,Type=Integer,Description=\"Depth of variant-supporting bases on forward strand (reads2plus)\">"
            )?;
            writeln!(
                w,
                "##FORMAT=<ID=ADR,Number=1,Type=Integer,Description=\"Depth of variant-supporting bases on reverse strand (reads2minus)\">"
            )?;
            write!(w, "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT")?;
            for i in 0..n_samples {
                if i < cfg.vcf_sample_names.len() {
                    write!(w, "\t{}", cfg.vcf_sample_names[i])?;
                } else {
                    write!(w, "\tSample{}", i + 1)?;
                }
            }
            writeln!(w)?;
        } else {
            writeln!(
                w,
                "Chrom\tPosition\tRef\tVar\tCons:Cov:Reads1:Reads2:Freq:P-value\tStrandFilter:R1+:R1-:R2+:R2-:pval\tSamplesRef\tSamplesHet\tSamplesHom\tSamplesNC\tCons:Cov:Reads1:Reads2:Freq:P-value"
            )?;
        }
    } else {
        writeln!(
            w,
            "Chrom\tPosition\tRef\tCons\tReads1\tReads2\tVarFreq\tStrands1\tStrands2\tQual1\tQual2\tPvalue\tMapQual1\tMapQual2\tReads1Plus\tReads1Minus\tReads2Plus\tReads2Minus\tVarAllele"
        )?;
    }
    Ok(())
}

fn process_chunk_cpu(chunk: &[u8], cfg: &CallConfig) -> Result<(String, CallSummary), String> {
    let mut out = String::with_capacity(chunk.len() / 8 + 256);
    let mut summary = CallSummary::default();
    let mut cols: Vec<&[u8]> = Vec::with_capacity(32);
    let mut tallies: Vec<SampleTally> = Vec::with_capacity(8);
    let mut scratch = CallerScratch::with_capacity(8);

    for raw_line in chunk.split(|&b| b == b'\n') {
        let line = pileup::trim_line(raw_line);
        if line.is_empty() {
            continue;
        }
        pileup::split_tabs(line, &mut cols);
        if cols.len() < 6 {
            return Err(format!(
                "corrupt pileup/mpileup line: expected at least 6 columns, got {}",
                cols.len()
            ));
        }
        let chrom = std::str::from_utf8(cols[0])
            .map_err(|_| "non-UTF8 chromosome name in pileup".to_string())?;
        let pos = pileup::parse_u32(cols[1])
            .ok_or_else(|| format!("invalid position '{}'", String::from_utf8_lossy(cols[1])))?;
        let ref_base = if cols[2].is_empty() { b'N' } else { cols[2][0] };

        if cfg.mode.is_mpileup() {
            if !(cols.len() - 3).is_multiple_of(3) {
                return Err(format!(
                    "corrupt mpileup line at {chrom}:{pos}: {} columns",
                    cols.len()
                ));
            }
            let n_samp = (cols.len() - 3) / 3;
            tallies.clear();
            for s in 0..n_samp {
                let d_col = cols[3 + 3 * s];
                let b_col = cols[4 + 3 * s];
                let q_col = cols[5 + 3 * s];
                let raw_depth = pileup::parse_u32(d_col).ok_or_else(|| {
                    format!(
                        "invalid depth '{}' at {chrom}:{pos}",
                        String::from_utf8_lossy(d_col)
                    )
                })?;
                tallies.push(pileup::parse_sample(
                    raw_depth,
                    ref_base,
                    b_col,
                    q_col,
                    cfg.min_avg_qual,
                ));
            }
            call_mpileup_locus(
                chrom,
                pos,
                ref_base,
                &tallies,
                cfg,
                &mut scratch,
                &mut out,
                &mut summary,
            );
        } else {
            // pileup2* supports 6-col (depth=3, bases=4, quals=5) and 10-col legacy (depth=7, bases=8, quals=9)
            let (d_idx, b_idx, q_idx) = if cols.len() == 10 {
                (7, 8, 9)
            } else {
                (3, 4, 5)
            };
            let raw_depth = pileup::parse_u32(cols[d_idx]).ok_or_else(|| {
                format!(
                    "invalid depth '{}' at {chrom}:{pos}",
                    String::from_utf8_lossy(cols[d_idx])
                )
            })?;
            let tally = pileup::parse_sample(
                raw_depth,
                ref_base,
                cols[b_idx],
                cols[q_idx],
                cfg.min_avg_qual,
            );
            call_pileup_locus(chrom, pos, ref_base, &tally, cfg, &mut out, &mut summary);
        }
    }

    Ok((out, summary))
}

struct ParsedLineMeta<'a> {
    chrom: &'a str,
    pos: u32,
    ref_base: u8,
    first_sample: usize,
    n_samples: usize,
}

struct SampleSliceMeta<'a> {
    raw_depth: u32,
    bases: &'a [u8],
    quals: &'a [u8],
}

fn process_gpu_batched<W: Write>(
    data: &[u8],
    cfg: &CallConfig,
    gpu: &CudaBackend,
    w: &mut W,
) -> Result<CallSummary, String> {
    const BATCH_SAMPLES: usize = 262_144;
    let base_ptr = data.as_ptr() as usize;
    let min_qual_ascii = cfg.min_avg_qual.saturating_add(33);

    let mut summary = CallSummary::default();
    let mut cols: Vec<&[u8]> = Vec::with_capacity(32);
    let mut line_metas: Vec<ParsedLineMeta<'_>> = Vec::with_capacity(BATCH_SAMPLES);
    let mut samp_metas: Vec<SampleSliceMeta<'_>> = Vec::with_capacity(BATCH_SAMPLES);
    let mut descs: Vec<VsGpuSampleDesc> = Vec::with_capacity(BATCH_SAMPLES);
    let mut gpu_outs: Vec<VsGpuSampleOut> = Vec::new();
    let mut batch_start_off = 0usize;
    let mut batch_end_off = 0usize;

    let flush_batch = |line_metas: &mut Vec<ParsedLineMeta<'_>>,
                       samp_metas: &mut Vec<SampleSliceMeta<'_>>,
                       descs: &mut Vec<VsGpuSampleDesc>,
                       gpu_outs: &mut Vec<VsGpuSampleOut>,
                       batch_start_off: usize,
                       batch_end_off: usize,
                       summary: &mut CallSummary,
                       w: &mut W|
     -> Result<(), String> {
        if descs.is_empty() {
            return Ok(());
        }
        let raw_slice = &data[batch_start_off..batch_end_off];
        gpu_outs.resize(descs.len(), VsGpuSampleOut::default());
        gpu.tally_batch(raw_slice, descs, gpu_outs)?;

        let mut out_buf = String::with_capacity(line_metas.len() * 64);
        let mut tallies = Vec::with_capacity(8);
        let mut scratch = CallerScratch::with_capacity(8);
        for lm in line_metas.iter() {
            let ref_code = stats::base_to_code(lm.ref_base);
            if cfg.mode.is_mpileup() {
                tallies.clear();
                for s in 0..lm.n_samples {
                    let si = lm.first_sample + s;
                    let sm = &samp_metas[si];
                    let go = &gpu_outs[si];
                    let t = if go.has_indel != 0 {
                        pileup::parse_sample_with_indels(
                            sm.raw_depth,
                            ref_code,
                            sm.bases,
                            sm.quals,
                            min_qual_ascii,
                        )
                    } else {
                        SampleTally::from_gpu_out(sm.raw_depth, ref_code, go)
                    };
                    tallies.push(t);
                }
                call_mpileup_locus(
                    lm.chrom,
                    lm.pos,
                    lm.ref_base,
                    &tallies,
                    cfg,
                    &mut scratch,
                    &mut out_buf,
                    summary,
                );
            } else {
                let si = lm.first_sample;
                let sm = &samp_metas[si];
                let go = &gpu_outs[si];
                let t = if go.has_indel != 0 {
                    pileup::parse_sample_with_indels(
                        sm.raw_depth,
                        ref_code,
                        sm.bases,
                        sm.quals,
                        min_qual_ascii,
                    )
                } else {
                    SampleTally::from_gpu_out(sm.raw_depth, ref_code, go)
                };
                call_pileup_locus(
                    lm.chrom,
                    lm.pos,
                    lm.ref_base,
                    &t,
                    cfg,
                    &mut out_buf,
                    summary,
                );
            }
        }
        w.write_all(out_buf.as_bytes())
            .map_err(|e| format!("write error: {e}"))?;
        line_metas.clear();
        samp_metas.clear();
        descs.clear();
        Ok(())
    };

    for raw_line in data.split(|&b| b == b'\n') {
        let line = pileup::trim_line(raw_line);
        if line.is_empty() {
            continue;
        }
        let line_start = line.as_ptr() as usize - base_ptr;
        let line_end = line_start + line.len();

        if descs.is_empty() {
            batch_start_off = line_start;
        }
        pileup::split_tabs(line, &mut cols);
        if cols.len() < 6 {
            return Err(format!(
                "corrupt pileup/mpileup line: expected at least 6 columns, got {}",
                cols.len()
            ));
        }
        let chrom = std::str::from_utf8(cols[0])
            .map_err(|_| "non-UTF8 chromosome name in pileup".to_string())?;
        let pos = pileup::parse_u32(cols[1])
            .ok_or_else(|| format!("invalid position '{}'", String::from_utf8_lossy(cols[1])))?;
        let ref_base = if cols[2].is_empty() { b'N' } else { cols[2][0] };
        let ref_code = stats::base_to_code(ref_base);

        let first_sample = descs.len();
        if cfg.mode.is_mpileup() {
            if !(cols.len() - 3).is_multiple_of(3) {
                return Err(format!(
                    "corrupt mpileup line at {chrom}:{pos}: {} columns",
                    cols.len()
                ));
            }
            let n_samp = (cols.len() - 3) / 3;
            for s in 0..n_samp {
                let d_col = cols[3 + 3 * s];
                let b_col = cols[4 + 3 * s];
                let q_col = cols[5 + 3 * s];
                let raw_depth = pileup::parse_u32(d_col).ok_or_else(|| {
                    format!(
                        "invalid depth '{}' at {chrom}:{pos}",
                        String::from_utf8_lossy(d_col)
                    )
                })?;
                let b_off = (b_col.as_ptr() as usize - base_ptr) - batch_start_off;
                let q_off = (q_col.as_ptr() as usize - base_ptr) - batch_start_off;
                let is_empty_sample =
                    raw_depth == 0 || b_col.is_empty() || (b_col.len() == 1 && b_col[0] == b'*' && q_col.is_empty());
                descs.push(VsGpuSampleDesc {
                    base_off: b_off as u64,
                    qual_off: q_off as u64,
                    base_len: if is_empty_sample { 0 } else { b_col.len() as u32 },
                    qual_len: if is_empty_sample { 0 } else { q_col.len() as u32 },
                    ref_code,
                    min_qual_ascii,
                    _pad: 0,
                });
                samp_metas.push(SampleSliceMeta {
                    raw_depth,
                    bases: b_col,
                    quals: q_col,
                });
            }
            line_metas.push(ParsedLineMeta {
                chrom,
                pos,
                ref_base,
                first_sample,
                n_samples: n_samp,
            });
        } else {
            let (d_idx, b_idx, q_idx) = if cols.len() == 10 {
                (7, 8, 9)
            } else {
                (3, 4, 5)
            };
            let raw_depth = pileup::parse_u32(cols[d_idx]).ok_or_else(|| {
                format!(
                    "invalid depth '{}' at {chrom}:{pos}",
                    String::from_utf8_lossy(cols[d_idx])
                )
            })?;
            let b_col = cols[b_idx];
            let q_col = cols[q_idx];
            let b_off = (b_col.as_ptr() as usize - base_ptr) - batch_start_off;
            let q_off = (q_col.as_ptr() as usize - base_ptr) - batch_start_off;
            let is_empty_sample =
                raw_depth == 0 || b_col.is_empty() || (b_col.len() == 1 && b_col[0] == b'*' && q_col.is_empty());
            descs.push(VsGpuSampleDesc {
                base_off: b_off as u64,
                qual_off: q_off as u64,
                base_len: if is_empty_sample { 0 } else { b_col.len() as u32 },
                qual_len: if is_empty_sample { 0 } else { q_col.len() as u32 },
                ref_code,
                min_qual_ascii,
                _pad: 0,
            });
            samp_metas.push(SampleSliceMeta {
                raw_depth,
                bases: b_col,
                quals: q_col,
            });
            line_metas.push(ParsedLineMeta {
                chrom,
                pos,
                ref_base,
                first_sample,
                n_samples: 1,
            });
        }
        batch_end_off = line_end;

        if descs.len() >= BATCH_SAMPLES || (batch_end_off - batch_start_off) >= 64 * 1024 * 1024 {
            flush_batch(
                &mut line_metas,
                &mut samp_metas,
                &mut descs,
                &mut gpu_outs,
                batch_start_off,
                batch_end_off,
                &mut summary,
                w,
            )?;
        }
    }

    flush_batch(
        &mut line_metas,
        &mut samp_metas,
        &mut descs,
        &mut gpu_outs,
        batch_start_off,
        batch_end_off,
        &mut summary,
        w,
    )?;

    Ok(summary)
}

type ChunkCallResult = Result<(String, CallSummary), String>;

pub fn run_caller<W: Write>(
    data: &[u8],
    cfg: &CallConfig,
    gpu: Option<&CudaBackend>,
    w: &mut W,
) -> Result<CallSummary, String> {
    let n_samples = detect_num_samples(data)?;
    write_header(w, cfg, n_samples).map_err(|e| format!("failed to write header: {e}"))?;

    if data.is_empty() {
        return Ok(CallSummary::default());
    }

    if let Some(gpu_backend) = gpu {
        return process_gpu_batched(data, cfg, gpu_backend, w);
    }

    let n_threads = cfg.threads.max(1);
    if n_threads == 1 {
        let stream_chunks = (data.len() / (2 * 1024 * 1024)).max(1);
        let chunks = mmap::split_line_chunks(data, stream_chunks);
        let mut total = CallSummary::default();
        for (st, en) in chunks {
            let (out, sub) = process_chunk_cpu(&data[st..en], cfg)?;
            w.write_all(out.as_bytes())
                .map_err(|e| format!("write error: {e}"))?;
            total.merge(&sub);
        }
        return Ok(total);
    }

    let chunks = mmap::split_line_chunks(data, n_threads * 4);
    if chunks.len() <= 1 {
        let (out, summary) = process_chunk_cpu(data, cfg)?;
        w.write_all(out.as_bytes())
            .map_err(|e| format!("write error: {e}"))?;
        return Ok(summary);
    }

    let n_chunks = chunks.len();
    let results: Vec<std::sync::Mutex<Option<ChunkCallResult>>> = (0..n_chunks)
        .map(|_| std::sync::Mutex::new(None))
        .collect();
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let results_ref = &results;
    let chunks_ref = &chunks;
    let next_ref = &next_idx;
    let cfg_arc = Arc::new(cfg.clone());

    thread::scope(|s| {
        for _ in 0..n_threads.min(n_chunks) {
            let cfg_c = Arc::clone(&cfg_arc);
            s.spawn(move || loop {
                let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= n_chunks {
                    break;
                }
                let (st, en) = chunks_ref[idx];
                let res = process_chunk_cpu(&data[st..en], &cfg_c);
                *results_ref[idx].lock().unwrap() = Some(res);
            });
        }
    });

    let mut total = CallSummary::default();
    for slot in results {
        let res = slot.into_inner().unwrap().unwrap()?;
        w.write_all(res.0.as_bytes())
            .map_err(|e| format!("write error: {e}"))?;
        total.merge(&res.1);
    }
    Ok(total)
}
