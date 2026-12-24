//! Paired Normal-Tumor somatic variant calling (`varscan somatic`):
//! supports both 2-file mode (`normal.pileup tumor.pileup [outbase]`) and
//! `--mpileup 1` 2-sample mpileup mode (multi-threaded CPU SIMD & optional GPU batching).

use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::sync::Arc;
use std::thread;

use crate::gpu::{CudaBackend, VsGpuSampleDesc, VsGpuSampleOut, VsGpuSomaticPair, VsGpuSomaticPvals};
use crate::mmap;
use crate::pileup::{self, AlleleKind, BestVariant, SampleTally};
use crate::simd;
use crate::stats;

#[derive(Clone, Debug)]
pub struct SomaticConfig {
    pub min_coverage_normal: u32,
    pub min_coverage_tumor: u32,
    pub min_reads2: u32,
    pub min_avg_qual: u8,
    pub min_var_freq: f64,
    pub min_freq_for_hom: f64,
    pub normal_purity: f64,
    pub tumor_purity: f64,
    pub p_value: f64,
    pub somatic_p_value: f64,
    pub strand_filter: bool,
    pub validation: bool,
    pub output_vcf: bool,
    pub mpileup_mode: bool,
    pub output_snp: String,
    pub output_indel: String,
    pub threads: usize,
}

impl Default for SomaticConfig {
    fn default() -> Self {
        Self {
            min_coverage_normal: 8,
            min_coverage_tumor: 6,
            min_reads2: 2,
            min_avg_qual: 15,
            min_var_freq: 0.20,
            min_freq_for_hom: 0.75,
            normal_purity: 1.0,
            tumor_purity: 1.0,
            p_value: 0.99,
            somatic_p_value: 0.05,
            strand_filter: false,
            validation: false,
            output_vcf: false,
            mpileup_mode: false,
            output_snp: "output.snp".to_string(),
            output_indel: "output.indel".to_string(),
            threads: 1,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SomaticSummary {
    pub positions_in_input: u64,
    pub sufficient_coverage: u64,
    pub called_reference: u64,
    pub mixed_filtered: u64,
    pub strand_filtered: u64,
    pub called_germline: u64,
    pub called_loh: u64,
    pub called_somatic: u64,
    pub called_unknown: u64,
}

impl SomaticSummary {
    fn merge(&mut self, o: &SomaticSummary) {
        self.positions_in_input += o.positions_in_input;
        self.sufficient_coverage += o.sufficient_coverage;
        self.called_reference += o.called_reference;
        self.mixed_filtered += o.mixed_filtered;
        self.strand_filtered += o.strand_filtered;
        self.called_germline += o.called_germline;
        self.called_loh += o.called_loh;
        self.called_somatic += o.called_somatic;
        self.called_unknown += o.called_unknown;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GtClass {
    Ref,
    Het,
    Hom,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SomaticStatus {
    Reference,
    Germline,
    Somatic,
    Loh,
    Unknown,
}

impl SomaticStatus {
    fn name(self) -> &'static str {
        match self {
            SomaticStatus::Reference => "Reference",
            SomaticStatus::Germline => "Germline",
            SomaticStatus::Somatic => "Somatic",
            SomaticStatus::Loh => "LOH",
            SomaticStatus::Unknown => "Unknown",
        }
    }

    fn vcf_ss(self) -> u8 {
        match self {
            SomaticStatus::Reference => 0,
            SomaticStatus::Germline => 1,
            SomaticStatus::Somatic => 2,
            SomaticStatus::Loh => 3,
            SomaticStatus::Unknown => 5,
        }
    }
}

fn classify_sample_gt(
    tally: &SampleTally,
    min_reads2: u32,
    eff_min_var_freq: f64,
    min_freq_for_hom: f64,
    p_value: f64,
) -> (GtClass, BestVariant) {
    let bv = tally.best_variant();
    if bv.allele == AlleleKind::None || bv.reads2 < min_reads2 || bv.freq < eff_min_var_freq {
        return (GtClass::Ref, bv);
    }

    let pval = if tally.indels.is_empty() {
        tally
            .gpu_best_var_pval
            .unwrap_or_else(|| simd::fisher_var_pval(bv.reads1, bv.reads2))
    } else {
        simd::fisher_var_pval(bv.reads1, bv.reads2)
    };

    if pval <= p_value {
        let is_hom = bv.freq >= min_freq_for_hom;
        (if is_hom { GtClass::Hom } else { GtClass::Het }, bv)
    } else {
        (GtClass::Ref, bv)
    }
}

#[inline]
fn format_gt_string(gt: GtClass, ref_up: u8, allele: &AlleleKind) -> String {
    if gt == GtClass::Ref {
        return (ref_up as char).to_string();
    }
    let is_hom = gt == GtClass::Hom;
    match allele {
        AlleleKind::None => (ref_up as char).to_string(),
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
    }
}

fn vcf_gt(gt: GtClass) -> &'static str {
    match gt {
        GtClass::Ref => "0/0",
        GtClass::Het => "0/1",
        GtClass::Hom => "1/1",
    }
}

fn format_vcf_ref_alt_somatic(ref_up: u8, allele: &AlleleKind, unknown_alt: Option<&str>) -> (String, String) {
    let r = (ref_up as char).to_string();
    if let Some(u) = unknown_alt {
        return (r, u.to_string());
    }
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

#[allow(clippy::too_many_arguments)]
fn evaluate_somatic_pair(
    chrom: &str,
    pos: u32,
    ref_base: u8,
    norm: &SampleTally,
    tum: &SampleTally,
    cfg: &SomaticConfig,
    precomputed_pvals: Option<VsGpuSomaticPvals>,
    out_snp: &mut String,
    out_indel: &mut String,
    summary: &mut SomaticSummary,
) {
    summary.positions_in_input += 1;
    if norm.qual_depth < cfg.min_coverage_normal || tum.qual_depth < cfg.min_coverage_tumor {
        return;
    }
    summary.sufficient_coverage += 1;

    let ref_up = ref_base.to_ascii_uppercase();
    let eff_norm_vf = cfg.min_var_freq * cfg.normal_purity;
    let eff_tum_vf = cfg.min_var_freq * cfg.tumor_purity;

    let (n_gt_cls, n_best) = classify_sample_gt(
        norm,
        cfg.min_reads2,
        eff_norm_vf,
        cfg.min_freq_for_hom,
        cfg.p_value,
    );
    let (t_gt_cls, t_best) = classify_sample_gt(
        tum,
        cfg.min_reads2,
        eff_tum_vf,
        cfg.min_freq_for_hom,
        cfg.p_value,
    );

    // Neither sample has a variant call -> Reference
    if n_gt_cls == GtClass::Ref && t_gt_cls == GtClass::Ref {
        summary.called_reference += 1;
        if cfg.validation {
            let n_ref_only = norm.stats_for_allele(&AlleleKind::None);
            let t_ref_only = tum.stats_for_allele(&AlleleKind::None);
            emit_somatic_record(
                chrom,
                pos,
                ref_up,
                &AlleleKind::None,
                None,
                &n_ref_only,
                &t_ref_only,
                n_gt_cls,
                t_gt_cls,
                &AlleleKind::None,
                &AlleleKind::None,
                SomaticStatus::Reference,
                1.0,
                1.0,
                norm.raw_depth,
                tum.raw_depth,
                cfg.output_vcf,
                out_snp,
            );
        }
        return;
    }

    // Both called variants with DIFFERENT alleles
    if n_gt_cls != GtClass::Ref && t_gt_cls != GtClass::Ref && n_best.allele != t_best.allele {
        if n_best.allele.is_indel() != t_best.allele.is_indel() {
            summary.mixed_filtered += 1;
            return;
        }
        if cfg.strand_filter
            && !stats::passes_somatic_strand_filter(
                t_best.reads1_plus,
                t_best.reads1_minus,
                t_best.reads2_plus,
                t_best.reads2_minus,
            )
        {
            summary.strand_filtered += 1;
            return;
        }
        let p_right = simd::fisher_right_tail(
            n_best.reads1,
            n_best.reads2,
            t_best.reads1,
            t_best.reads2,
        );
        summary.called_unknown += 1;
        let combined_var = format!("{}/{}", n_best.allele.format_var(), t_best.allele.format_var());
        let dst = if n_best.allele.is_indel() {
            out_indel
        } else {
            out_snp
        };
        emit_somatic_record(
            chrom,
            pos,
            ref_up,
            &t_best.allele,
            Some(&combined_var),
            &n_best,
            &t_best,
            n_gt_cls,
            t_gt_cls,
            &n_best.allele,
            &t_best.allele,
            SomaticStatus::Unknown,
            1.0,
            p_right,
            norm.raw_depth,
            tum.raw_depth,
            cfg.output_vcf,
            dst,
        );
        return;
    }

    // Single shared target variant allele
    let target_allele = if t_gt_cls != GtClass::Ref {
        t_best.allele.clone()
    } else {
        n_best.allele.clone()
    };

    let n_st = norm.stats_for_allele(&target_allele);
    let t_st = tum.stats_for_allele(&target_allele);

    if cfg.strand_filter
        && t_st.reads2 > 0
        && !stats::passes_somatic_strand_filter(
            t_st.reads1_plus,
            t_st.reads1_minus,
            t_st.reads2_plus,
            t_st.reads2_minus,
        )
    {
        summary.strand_filtered += 1;
        return;
    }

    let (p_right, p_left, p_comb) = if let Some(gp) = precomputed_pvals {
        (gp.p_right, gp.p_left, gp.p_combined_var)
    } else {
        (
            simd::fisher_right_tail(n_st.reads1, n_st.reads2, t_st.reads1, t_st.reads2),
            simd::fisher_left_tail(n_st.reads1, n_st.reads2, t_st.reads1, t_st.reads2),
            simd::fisher_var_pval(n_st.reads1 + t_st.reads1, n_st.reads2 + t_st.reads2),
        )
    };

    let (status, var_p, som_p) = match (n_gt_cls, t_gt_cls) {
        (GtClass::Ref, GtClass::Het) | (GtClass::Ref, GtClass::Hom) => {
            if p_right <= cfg.somatic_p_value {
                (SomaticStatus::Somatic, 1.0, p_right)
            } else {
                (SomaticStatus::Reference, 1.0, p_right)
            }
        }
        (GtClass::Het, GtClass::Het) => {
            if t_st.freq > n_st.freq && p_right <= cfg.somatic_p_value {
                (SomaticStatus::Somatic, 1.0, p_right)
            } else {
                (SomaticStatus::Germline, p_comb, p_right)
            }
        }
        (GtClass::Hom, GtClass::Hom) => (SomaticStatus::Germline, p_comb, p_right),
        (GtClass::Het, GtClass::Hom) => {
            if p_right <= cfg.somatic_p_value {
                (SomaticStatus::Loh, 1.0, p_right)
            } else {
                (SomaticStatus::Germline, p_comb, p_right)
            }
        }
        (GtClass::Het, GtClass::Ref) | (GtClass::Hom, GtClass::Ref) => {
            if p_left <= cfg.somatic_p_value {
                (SomaticStatus::Loh, 1.0, p_left)
            } else {
                (SomaticStatus::Reference, 1.0, p_right)
            }
        }
        (GtClass::Hom, GtClass::Het) => {
            if p_left <= cfg.somatic_p_value {
                (SomaticStatus::Loh, 1.0, p_left)
            } else {
                (SomaticStatus::Germline, p_comb, p_right)
            }
        }
        (GtClass::Ref, GtClass::Ref) => (SomaticStatus::Reference, 1.0, 1.0),
    };

    match status {
        SomaticStatus::Reference => summary.called_reference += 1,
        SomaticStatus::Germline => summary.called_germline += 1,
        SomaticStatus::Somatic => summary.called_somatic += 1,
        SomaticStatus::Loh => summary.called_loh += 1,
        SomaticStatus::Unknown => summary.called_unknown += 1,
    }

    if status == SomaticStatus::Reference && !cfg.validation {
        return;
    }

    let dst = if target_allele.is_indel() {
        out_indel
    } else {
        out_snp
    };
    emit_somatic_record(
        chrom,
        pos,
        ref_up,
        &target_allele,
        None,
        &n_st,
        &t_st,
        n_gt_cls,
        t_gt_cls,
        &n_best.allele,
        &t_best.allele,
        status,
        var_p,
        som_p,
        norm.raw_depth,
        tum.raw_depth,
        cfg.output_vcf,
        dst,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_somatic_record(
    chrom: &str,
    pos: u32,
    ref_up: u8,
    allele: &AlleleKind,
    unknown_alt: Option<&str>,
    n_st: &BestVariant,
    t_st: &BestVariant,
    n_gt_cls: GtClass,
    t_gt_cls: GtClass,
    n_allele: &AlleleKind,
    t_allele: &AlleleKind,
    status: SomaticStatus,
    var_p: f64,
    som_p: f64,
    n_dp: u32,
    t_dp: u32,
    output_vcf: bool,
    out: &mut String,
) {
    if output_vcf {
        let (vref, valt) = format_vcf_ref_alt_somatic(ref_up, allele, unknown_alt);
        let dp = n_dp + t_dp;
        let ss = status.vcf_ss();
        let ssc = if status == SomaticStatus::Unknown {
            0
        } else {
            stats::phred_from_pval(som_p)
        };
        let som_flag = if status == SomaticStatus::Somatic {
            ";SOMATIC"
        } else {
            ""
        };
        let _ = write!(
            out,
            "{chrom}\t{pos}\t.\t{vref}\t{valt}\t.\tPASS\tDP={dp}{som_flag};SS={ss};SSC={ssc};GPV=",
        );
        stats::write_sci(out, var_p);
        out.push_str(";SPV=");
        stats::write_sci(out, som_p);
        let _ = write!(
            out,
            "\tGT:GQ:DP:RD:AD:FREQ:DP4\t{}:.:{n_dp}:{}:{}:",
            vcf_gt(n_gt_cls),
            n_st.reads1,
            n_st.reads2,
        );
        stats::write_pct(out, n_st.freq);
        let _ = write!(
            out,
            ":{},{},{},{}\t{}:.:{t_dp}:{}:{}:",
            n_st.reads1_plus,
            n_st.reads1_minus,
            n_st.reads2_plus,
            n_st.reads2_minus,
            vcf_gt(t_gt_cls),
            t_st.reads1,
            t_st.reads2,
        );
        stats::write_pct(out, t_st.freq);
        let _ = writeln!(
            out,
            ":{},{},{},{}",
            t_st.reads1_plus,
            t_st.reads1_minus,
            t_st.reads2_plus,
            t_st.reads2_minus,
        );
    } else {
        let n_gt_str = format_gt_string(n_gt_cls, ref_up, n_allele);
        let t_gt_str = format_gt_string(t_gt_cls, ref_up, t_allele);
        let var_col = if let Some(u) = unknown_alt {
            u.to_string()
        } else if *allele == AlleleKind::None {
            String::new()
        } else {
            allele.format_var()
        };
        let _ = write!(
            out,
            "{chrom}\t{pos}\t{}\t{var_col}\t{}\t{}\t",
            ref_up as char, n_st.reads1, n_st.reads2,
        );
        stats::write_pct(out, n_st.freq);
        let _ = write!(
            out,
            "\t{n_gt_str}\t{}\t{}\t",
            t_st.reads1, t_st.reads2,
        );
        stats::write_pct(out, t_st.freq);
        let _ = writeln!(
            out,
            "\t{t_gt_str}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            status.name(),
            stats::format_java_double(var_p),
            stats::format_java_double(som_p),
            t_st.reads1_plus,
            t_st.reads1_minus,
            t_st.reads2_plus,
            t_st.reads2_minus,
            n_st.reads1_plus,
            n_st.reads1_minus,
            n_st.reads2_plus,
            n_st.reads2_minus,
        );
    }
}

fn write_somatic_header<W: Write>(w: &mut W, output_vcf: bool) -> io::Result<()> {
    if output_vcf {
        writeln!(w, "##fileformat=VCFv4.1")?;
        writeln!(w, "##source=VarScan2")?;
        writeln!(
            w,
            "##INFO=<ID=DP,Number=1,Type=Integer,Description=\"Total depth of quality bases\">"
        )?;
        writeln!(
            w,
            "##INFO=<ID=SOMATIC,Number=0,Type=Flag,Description=\"Indicates if record is a somatic mutation\">"
        )?;
        writeln!(
            w,
            "##INFO=<ID=SS,Number=1,Type=String,Description=\"Somatic status of variant (0=Reference,1=Germline,2=Somatic,3=LOH, or 5=Unknown)\">"
        )?;
        writeln!(
            w,
            "##INFO=<ID=SSC,Number=1,Type=String,Description=\"Somatic score in Phred scale (0-255) derived from somatic p-value\">"
        )?;
        writeln!(
            w,
            "##INFO=<ID=GPV,Number=1,Type=Float,Description=\"Fisher's Exact Test P-value of tumor+normal versus no variant for Germline calls\">"
        )?;
        writeln!(
            w,
            "##INFO=<ID=SPV,Number=1,Type=Float,Description=\"Fisher's Exact Test P-value of tumor versus normal for Somatic/LOH calls\">"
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
        writeln!(w, "##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Read Depth\">")?;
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
            "##FORMAT=<ID=DP4,Number=1,Type=String,Description=\"Strand read counts: ref/fwd, ref/rev, var/fwd, var/rev\">"
        )?;
        writeln!(
            w,
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tNORMAL\tTUMOR"
        )?;
    } else {
        writeln!(
            w,
            "chrom\tposition\tref\tvar\tnormal_reads1\tnormal_reads2\tnormal_var_freq\tnormal_gt\ttumor_reads1\ttumor_reads2\ttumor_var_freq\ttumor_gt\tsomatic_status\tvariant_p_value\tsomatic_p_value\ttumor_reads1_plus\ttumor_reads1_minus\ttumor_reads2_plus\ttumor_reads2_minus\tnormal_reads1_plus\tnormal_reads1_minus\tnormal_reads2_plus\tnormal_reads2_minus"
        )?;
    }
    Ok(())
}

fn process_somatic_mpileup_chunk(
    chunk: &[u8],
    cfg: &SomaticConfig,
) -> Result<(String, String, SomaticSummary), String> {
    let mut out_snp = String::with_capacity(chunk.len() / 16 + 256);
    let mut out_indel = String::with_capacity(chunk.len() / 64 + 256);
    let mut summary = SomaticSummary::default();
    let mut cols: Vec<&[u8]> = Vec::with_capacity(12);

    for raw_line in chunk.split(|&b| b == b'\n') {
        let line = pileup::trim_line(raw_line);
        if line.is_empty() {
            continue;
        }
        pileup::split_tabs(line, &mut cols);
        if cols.len() < 9 {
            return Err(format!(
                "corrupt 2-sample somatic mpileup line: expected >= 9 columns, got {}",
                cols.len()
            ));
        }
        let chrom = std::str::from_utf8(cols[0])
            .map_err(|_| "non-UTF8 chromosome name in somatic mpileup".to_string())?;
        let pos = pileup::parse_u32(cols[1])
            .ok_or_else(|| format!("invalid position '{}'", String::from_utf8_lossy(cols[1])))?;
        let ref_base = if cols[2].is_empty() { b'N' } else { cols[2][0] };
        let nd = pileup::parse_u32(cols[3]).ok_or_else(|| "invalid normal depth".to_string())?;
        let td = pileup::parse_u32(cols[6]).ok_or_else(|| "invalid tumor depth".to_string())?;

        let norm = pileup::parse_sample(nd, ref_base, cols[4], cols[5], cfg.min_avg_qual);
        let tum = pileup::parse_sample(td, ref_base, cols[7], cols[8], cfg.min_avg_qual);

        evaluate_somatic_pair(
            chrom,
            pos,
            ref_base,
            &norm,
            &tum,
            cfg,
            None,
            &mut out_snp,
            &mut out_indel,
            &mut summary,
        );
    }

    Ok((out_snp, out_indel, summary))
}

struct SomLineMeta<'a> {
    chrom: &'a str,
    pos: u32,
    ref_base: u8,
    nd: u32,
    nb: &'a [u8],
    nq: &'a [u8],
    td: u32,
    tb: &'a [u8],
    tq: &'a [u8],
}

fn run_somatic_mpileup_gpu(
    data: &[u8],
    cfg: &SomaticConfig,
    gpu: &CudaBackend,
    w_snp: &mut BufWriter<File>,
    w_indel: &mut BufWriter<File>,
) -> Result<SomaticSummary, String> {
    const BATCH_LINES: usize = 131_072;
    let base_ptr = data.as_ptr() as usize;
    let min_qual_ascii = cfg.min_avg_qual.saturating_add(33);

    let mut summary = SomaticSummary::default();
    let mut cols: Vec<&[u8]> = Vec::with_capacity(12);
    let mut metas: Vec<SomLineMeta<'_>> = Vec::with_capacity(BATCH_LINES);
    let mut descs: Vec<VsGpuSampleDesc> = Vec::with_capacity(BATCH_LINES * 2);
    let mut gpu_outs: Vec<VsGpuSampleOut> = Vec::new();
    let mut batch_start_off = 0usize;
    let mut batch_end_off = 0usize;

    let flush = |metas: &mut Vec<SomLineMeta<'_>>,
                 descs: &mut Vec<VsGpuSampleDesc>,
                 gpu_outs: &mut Vec<VsGpuSampleOut>,
                 batch_start_off: usize,
                 batch_end_off: usize,
                 summary: &mut SomaticSummary,
                 w_snp: &mut BufWriter<File>,
                 w_indel: &mut BufWriter<File>|
     -> Result<(), String> {
        if metas.is_empty() {
            return Ok(());
        }
        let raw_slice = &data[batch_start_off..batch_end_off];
        gpu_outs.resize(descs.len(), VsGpuSampleOut::default());
        gpu.tally_batch(raw_slice, descs, gpu_outs)?;

        // Stage 1: materialize tallies & gather pairs needing 2x2 somatic Fisher on GPU
        let n_lines = metas.len();
        let mut tallies_n: Vec<SampleTally> = Vec::with_capacity(n_lines);
        let mut tallies_t: Vec<SampleTally> = Vec::with_capacity(n_lines);
        let mut fisher_pairs: Vec<VsGpuSomaticPair> = Vec::new();
        let mut pair_indices: Vec<usize> = Vec::new();

        for (i, m) in metas.iter().enumerate() {
            let ref_code = stats::base_to_code(m.ref_base);
            let gn = &gpu_outs[2 * i];
            let gt = &gpu_outs[2 * i + 1];
            let tn = if gn.has_indel != 0 {
                pileup::parse_sample_with_indels(m.nd, ref_code, m.nb, m.nq, min_qual_ascii)
            } else {
                SampleTally::from_gpu_out(m.nd, ref_code, gn)
            };
            let tt = if gt.has_indel != 0 {
                pileup::parse_sample_with_indels(m.td, ref_code, m.tb, m.tq, min_qual_ascii)
            } else {
                SampleTally::from_gpu_out(m.td, ref_code, gt)
            };

            if tn.qual_depth >= cfg.min_coverage_normal && tt.qual_depth >= cfg.min_coverage_tumor {
                let nbv = tn.best_variant();
                let tbv = tt.best_variant();
                let eff_n = cfg.min_var_freq * cfg.normal_purity;
                let eff_t = cfg.min_var_freq * cfg.tumor_purity;
                let n_is_var = nbv.reads2 >= cfg.min_reads2 && nbv.freq >= eff_n;
                let t_is_var = tbv.reads2 >= cfg.min_reads2 && tbv.freq >= eff_t;
                if n_is_var || t_is_var {
                    let target = if t_is_var { &tbv.allele } else { &nbv.allele };
                    if !(n_is_var && t_is_var && nbv.allele != tbv.allele) {
                        let ns = tn.stats_for_allele(target);
                        let ts = tt.stats_for_allele(target);
                        fisher_pairs.push(VsGpuSomaticPair {
                            n_r1: ns.reads1,
                            n_r2: ns.reads2,
                            t_r1: ts.reads1,
                            t_r2: ts.reads2,
                        });
                        pair_indices.push(i);
                    }
                }
            }
            tallies_n.push(tn);
            tallies_t.push(tt);
        }

        // Stage 2: batch exact double-precision 2x2 somatic Fisher on GPU!
        let mut fisher_pvals = vec![VsGpuSomaticPvals::default(); fisher_pairs.len()];
        if !fisher_pairs.is_empty() {
            gpu.somatic_fisher_batch(&fisher_pairs, &mut fisher_pvals)?;
        }

        let mut out_snp = String::with_capacity(n_lines * 32);
        let mut out_indel = String::with_capacity(n_lines * 8);
        let mut fp_cursor = 0usize;

        for (i, m) in metas.iter().enumerate() {
            let pre = if fp_cursor < pair_indices.len() && pair_indices[fp_cursor] == i {
                let pv = fisher_pvals[fp_cursor];
                fp_cursor += 1;
                Some(pv)
            } else {
                None
            };
            evaluate_somatic_pair(
                m.chrom,
                m.pos,
                m.ref_base,
                &tallies_n[i],
                &tallies_t[i],
                cfg,
                pre,
                &mut out_snp,
                &mut out_indel,
                summary,
            );
        }

        w_snp
            .write_all(out_snp.as_bytes())
            .map_err(|e| format!("write error: {e}"))?;
        w_indel
            .write_all(out_indel.as_bytes())
            .map_err(|e| format!("write error: {e}"))?;
        metas.clear();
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
        if metas.is_empty() {
            batch_start_off = line_start;
        }

        pileup::split_tabs(line, &mut cols);
        if cols.len() < 9 {
            return Err(format!(
                "corrupt 2-sample somatic mpileup line: expected >= 9 columns, got {}",
                cols.len()
            ));
        }
        let chrom = std::str::from_utf8(cols[0])
            .map_err(|_| "non-UTF8 chromosome name in somatic mpileup".to_string())?;
        let pos = pileup::parse_u32(cols[1])
            .ok_or_else(|| format!("invalid position '{}'", String::from_utf8_lossy(cols[1])))?;
        let ref_base = if cols[2].is_empty() { b'N' } else { cols[2][0] };
        let ref_code = stats::base_to_code(ref_base);
        let nd = pileup::parse_u32(cols[3]).ok_or_else(|| "invalid normal depth".to_string())?;
        let td = pileup::parse_u32(cols[6]).ok_or_else(|| "invalid tumor depth".to_string())?;
        let nb = cols[4];
        let nq = cols[5];
        let tb = cols[7];
        let tq = cols[8];

        let n_empty = nd == 0 || nb.is_empty() || (nb.len() == 1 && nb[0] == b'*' && nq.is_empty());
        let t_empty = td == 0 || tb.is_empty() || (tb.len() == 1 && tb[0] == b'*' && tq.is_empty());

        descs.push(VsGpuSampleDesc {
            base_off: ((nb.as_ptr() as usize - base_ptr) - batch_start_off) as u64,
            qual_off: ((nq.as_ptr() as usize - base_ptr) - batch_start_off) as u64,
            base_len: if n_empty { 0 } else { nb.len() as u32 },
            qual_len: if n_empty { 0 } else { nq.len() as u32 },
            ref_code,
            min_qual_ascii,
            _pad: 0,
        });
        descs.push(VsGpuSampleDesc {
            base_off: ((tb.as_ptr() as usize - base_ptr) - batch_start_off) as u64,
            qual_off: ((tq.as_ptr() as usize - base_ptr) - batch_start_off) as u64,
            base_len: if t_empty { 0 } else { tb.len() as u32 },
            qual_len: if t_empty { 0 } else { tq.len() as u32 },
            ref_code,
            min_qual_ascii,
            _pad: 0,
        });
        metas.push(SomLineMeta {
            chrom,
            pos,
            ref_base,
            nd,
            nb,
            nq,
            td,
            tb,
            tq,
        });
        batch_end_off = line_end;

        if metas.len() >= BATCH_LINES || (batch_end_off - batch_start_off) >= 64 * 1024 * 1024 {
            flush(
                &mut metas,
                &mut descs,
                &mut gpu_outs,
                batch_start_off,
                batch_end_off,
                &mut summary,
                w_snp,
                w_indel,
            )?;
        }
    }

    flush(
        &mut metas,
        &mut descs,
        &mut gpu_outs,
        batch_start_off,
        batch_end_off,
        &mut summary,
        w_snp,
        w_indel,
    )?;

    Ok(summary)
}

type ChunkSomaticResult = Result<(String, String, SomaticSummary), String>;

pub fn run_somatic_mpileup(
    data: &[u8],
    cfg: &SomaticConfig,
    gpu: Option<&CudaBackend>,
) -> Result<SomaticSummary, String> {
    let f_snp = File::create(&cfg.output_snp)
        .map_err(|e| format!("failed to create '{}': {e}", cfg.output_snp))?;
    let f_indel = File::create(&cfg.output_indel)
        .map_err(|e| format!("failed to create '{}': {e}", cfg.output_indel))?;
    let mut w_snp = BufWriter::with_capacity(256 * 1024, f_snp);
    let mut w_indel = BufWriter::with_capacity(256 * 1024, f_indel);

    write_somatic_header(&mut w_snp, cfg.output_vcf).map_err(|e| format!("write error: {e}"))?;
    write_somatic_header(&mut w_indel, cfg.output_vcf).map_err(|e| format!("write error: {e}"))?;

    if data.is_empty() {
        w_snp.flush().ok();
        w_indel.flush().ok();
        return Ok(SomaticSummary::default());
    }

    if let Some(gpu_backend) = gpu {
        let s = run_somatic_mpileup_gpu(data, cfg, gpu_backend, &mut w_snp, &mut w_indel)?;
        w_snp.flush().map_err(|e| format!("flush error: {e}"))?;
        w_indel.flush().map_err(|e| format!("flush error: {e}"))?;
        return Ok(s);
    }

    let n_threads = cfg.threads.max(1);
    let chunks = mmap::split_line_chunks(data, if n_threads == 1 { 1 } else { n_threads * 4 });
    if n_threads == 1 || chunks.len() <= 1 {
        let (os, oi, summary) = process_somatic_mpileup_chunk(data, cfg)?;
        w_snp
            .write_all(os.as_bytes())
            .map_err(|e| format!("write error: {e}"))?;
        w_indel
            .write_all(oi.as_bytes())
            .map_err(|e| format!("write error: {e}"))?;
        w_snp.flush().map_err(|e| format!("flush error: {e}"))?;
        w_indel.flush().map_err(|e| format!("flush error: {e}"))?;
        return Ok(summary);
    }

    let n_chunks = chunks.len();
    let results: Vec<std::sync::Mutex<Option<ChunkSomaticResult>>> =
        (0..n_chunks).map(|_| std::sync::Mutex::new(None)).collect();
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
                let res = process_somatic_mpileup_chunk(&data[st..en], &cfg_c);
                *results_ref[idx].lock().unwrap() = Some(res);
            });
        }
    });

    let mut total = SomaticSummary::default();
    for slot in results {
        let (os, oi, sub) = slot.into_inner().unwrap().unwrap()?;
        w_snp
            .write_all(os.as_bytes())
            .map_err(|e| format!("write error: {e}"))?;
        w_indel
            .write_all(oi.as_bytes())
            .map_err(|e| format!("write error: {e}"))?;
        total.merge(&sub);
    }
    w_snp.flush().map_err(|e| format!("flush error: {e}"))?;
    w_indel.flush().map_err(|e| format!("flush error: {e}"))?;
    Ok(total)
}

/// Synchronized 2-file normal + tumor pileup walker (`varscan somatic normal.pileup tumor.pileup outbase`).
pub fn run_somatic_two_files(
    norm_data: &[u8],
    tum_data: &[u8],
    cfg: &SomaticConfig,
) -> Result<SomaticSummary, String> {
    let f_snp = File::create(&cfg.output_snp)
        .map_err(|e| format!("failed to create '{}': {e}", cfg.output_snp))?;
    let f_indel = File::create(&cfg.output_indel)
        .map_err(|e| format!("failed to create '{}': {e}", cfg.output_indel))?;
    let mut w_snp = BufWriter::with_capacity(256 * 1024, f_snp);
    let mut w_indel = BufWriter::with_capacity(256 * 1024, f_indel);

    write_somatic_header(&mut w_snp, cfg.output_vcf).map_err(|e| format!("write error: {e}"))?;
    write_somatic_header(&mut w_indel, cfg.output_vcf).map_err(|e| format!("write error: {e}"))?;

    let mut n_iter = norm_data
        .split(|&b| b == b'\n')
        .map(pileup::trim_line)
        .filter(|l| !l.is_empty());
    let mut t_iter = tum_data
        .split(|&b| b == b'\n')
        .map(pileup::trim_line)
        .filter(|l| !l.is_empty());

    let mut n_cur = n_iter.next();
    let mut t_cur = t_iter.next();
    let mut ncols: Vec<&[u8]> = Vec::with_capacity(12);
    let mut tcols: Vec<&[u8]> = Vec::with_capacity(12);
    let mut out_snp = String::with_capacity(65536);
    let mut out_indel = String::with_capacity(16384);
    let mut summary = SomaticSummary::default();

    while let (Some(nl), Some(tl)) = (n_cur, t_cur) {
        pileup::split_tabs(nl, &mut ncols);
        pileup::split_tabs(tl, &mut tcols);
        if ncols.len() < 6 || tcols.len() < 6 {
            return Err("corrupt pileup line in somatic 2-file input".to_string());
        }
        let n_chr = std::str::from_utf8(ncols[0]).map_err(|_| "non-UTF8 chrom".to_string())?;
        let t_chr = std::str::from_utf8(tcols[0]).map_err(|_| "non-UTF8 chrom".to_string())?;
        let n_pos = pileup::parse_u32(ncols[1]).ok_or_else(|| "invalid normal pos".to_string())?;
        let t_pos = pileup::parse_u32(tcols[1]).ok_or_else(|| "invalid tumor pos".to_string())?;

        if n_chr == t_chr {
            if n_pos < t_pos {
                n_cur = n_iter.next();
                continue;
            }
            if t_pos < n_pos {
                t_cur = t_iter.next();
                continue;
            }
            let ref_base = if ncols[2].is_empty() { b'N' } else { ncols[2][0] };
            let (nd_i, nb_i, nq_i) = if ncols.len() == 10 { (7, 8, 9) } else { (3, 4, 5) };
            let (td_i, tb_i, tq_i) = if tcols.len() == 10 { (7, 8, 9) } else { (3, 4, 5) };
            let nd = pileup::parse_u32(ncols[nd_i]).ok_or_else(|| "invalid normal depth".to_string())?;
            let td = pileup::parse_u32(tcols[td_i]).ok_or_else(|| "invalid tumor depth".to_string())?;

            let norm = pileup::parse_sample(nd, ref_base, ncols[nb_i], ncols[nq_i], cfg.min_avg_qual);
            let tum = pileup::parse_sample(td, ref_base, tcols[tb_i], tcols[tq_i], cfg.min_avg_qual);
            evaluate_somatic_pair(
                n_chr,
                n_pos,
                ref_base,
                &norm,
                &tum,
                cfg,
                None,
                &mut out_snp,
                &mut out_indel,
                &mut summary,
            );
            if out_snp.len() >= 131072 {
                w_snp
                    .write_all(out_snp.as_bytes())
                    .map_err(|e| format!("write error: {e}"))?;
                out_snp.clear();
            }
            if out_indel.len() >= 65536 {
                w_indel
                    .write_all(out_indel.as_bytes())
                    .map_err(|e| format!("write error: {e}"))?;
                out_indel.clear();
            }
            n_cur = n_iter.next();
            t_cur = t_iter.next();
        } else if n_chr < t_chr {
            n_cur = n_iter.next();
        } else {
            t_cur = t_iter.next();
        }
    }

    if !out_snp.is_empty() {
        w_snp
            .write_all(out_snp.as_bytes())
            .map_err(|e| format!("write error: {e}"))?;
    }
    if !out_indel.is_empty() {
        w_indel
            .write_all(out_indel.as_bytes())
            .map_err(|e| format!("write error: {e}"))?;
    }
    w_snp.flush().map_err(|e| format!("flush error: {e}"))?;
    w_indel.flush().map_err(|e| format!("flush error: {e}"))?;
    Ok(summary)
}
