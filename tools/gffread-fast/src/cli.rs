//! CLI parsing for both `gffread` and `cuffcompare` plus FastBio flags.

use std::path::PathBuf;

use crate::gff::Strand;
use crate::simd::SimdLevel;

#[derive(Clone, Debug)]
pub struct CoordRange {
    pub strand: Option<Strand>,
    pub chr: Option<String>,
    pub start: u32,
    pub end: u32,
}

#[derive(Clone, Debug)]
pub struct GffreadArgs {
    pub input: String,
    pub genome: Option<PathBuf>,
    pub seq_info: Option<PathBuf>,
    pub out_gff: Option<String>,
    pub out_exons_fa: Option<PathBuf>,
    pub out_cds_fa: Option<PathBuf>,
    pub out_prot_fa: Option<PathBuf>,
    pub trackname: Option<String>,
    pub chr_replace: Option<PathBuf>,
    pub dupinfo: Option<PathBuf>,
    pub max_intron: Option<u32>,
    pub range: Option<CoordRange>,
    pub range_contained: bool,
    pub discard_single_exon: bool,
    pub coding_only: bool,
    pub full_attrs: bool,
    pub first_exon_attrs: bool,
    pub non_transcript: bool,
    pub discard_inframe_stop: bool,
    pub adjust_phase: bool,
    pub check_opp_strand: bool,
    pub canonical_splice: bool,
    pub complete_cds: bool,
    pub no_pseudo: bool,
    pub merge: bool,
    pub cluster_only: bool,
    pub collapse_contained: bool,
    pub no_contain_restriction: bool,
    pub force_exons: bool,
    pub warn_dups: bool,
    pub decode_url: bool,
    pub merge_close_exons: bool,
    pub write_exon_coords: bool,
    pub ensembl_gtf_to_gff3: bool,
    pub output_gtf: bool,
    pub output_bed: bool,
    pub sort_alpha: bool,
    pub sort_by: Option<PathBuf>,
    // FastBio flags
    pub device: String,
    pub gpu_id: i32,
    pub simd: SimdLevel,
    pub threads: usize,
}

impl Default for GffreadArgs {
    fn default() -> Self {
        Self {
            input: String::new(),
            genome: None,
            seq_info: None,
            out_gff: None,
            out_exons_fa: None,
            out_cds_fa: None,
            out_prot_fa: None,
            trackname: None,
            chr_replace: None,
            dupinfo: None,
            max_intron: None,
            range: None,
            range_contained: false,
            discard_single_exon: false,
            coding_only: false,
            full_attrs: false,
            first_exon_attrs: false,
            non_transcript: false,
            discard_inframe_stop: false,
            adjust_phase: false,
            check_opp_strand: false,
            canonical_splice: false,
            complete_cds: false,
            no_pseudo: false,
            merge: false,
            cluster_only: false,
            collapse_contained: false,
            no_contain_restriction: false,
            force_exons: false,
            warn_dups: false,
            decode_url: false,
            merge_close_exons: false,
            write_exon_coords: false,
            ensembl_gtf_to_gff3: false,
            output_gtf: false,
            output_bed: false,
            sort_alpha: false,
            sort_by: None,
            device: "cpu".into(),
            gpu_id: 0,
            simd: SimdLevel::Auto,
            threads: 1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CuffcompareArgs {
    pub ref_gff: Option<PathBuf>,
    pub input_list: Option<PathBuf>,
    pub inputs: Vec<String>,
    pub out_prefix: String,
    pub cprefix: String,
    pub exon_tol: u32,
    pub tss_tol: u32,
    pub sn_corr: bool,
    pub sp_corr: bool,
    pub discard_single_exon_both: bool,
    pub discard_single_exon_ref: bool,
    pub include_contained: bool,
    pub keep_5p_redundant: bool,
    pub generic_gff: bool,
    pub no_tmap_refmap: bool,
    pub verbose: bool,
    // FastBio flags
    pub device: String,
    pub gpu_id: i32,
    pub simd: SimdLevel,
    pub threads: usize,
}

impl Default for CuffcompareArgs {
    fn default() -> Self {
        Self {
            ref_gff: None,
            input_list: None,
            inputs: Vec::new(),
            out_prefix: "cuffcmp".into(),
            cprefix: "TCONS".into(),
            exon_tol: 100,
            tss_tol: 100,
            sn_corr: false,
            sp_corr: false,
            discard_single_exon_both: false,
            discard_single_exon_ref: false,
            include_contained: false,
            keep_5p_redundant: false,
            generic_gff: false,
            no_tmap_refmap: false,
            verbose: false,
            device: "cpu".into(),
            gpu_id: 0,
            simd: SimdLevel::Auto,
            threads: 1,
        }
    }
}

pub enum CliAction {
    Gffread(GffreadArgs),
    Cuffcompare(CuffcompareArgs),
    PrintHelp(&'static str),
    PrintVersion(&'static str),
}

fn parse_range(s: &str) -> Result<CoordRange, String> {
    let mut rest = s;
    let strand = if rest.starts_with('+') {
        rest = &rest[1..];
        Some(Strand::Plus)
    } else if rest.starts_with('-') {
        rest = &rest[1..];
        Some(Strand::Minus)
    } else {
        None
    };
    let (chr, coords) = if let Some(idx) = rest.rfind(':') {
        (Some(rest[..idx].to_string()), &rest[idx + 1..])
    } else {
        (None, rest)
    };
    let (a, b) = coords
        .split_once("..")
        .or_else(|| coords.split_once('-'))
        .ok_or_else(|| format!("invalid -r range '{s}' (expected [chr:]start..end)"))?;
    let start = a.parse::<u32>().map_err(|_| format!("invalid range start '{a}'"))?;
    let end = b.parse::<u32>().map_err(|_| format!("invalid range end '{b}'"))?;
    Ok(CoordRange { strand, chr, start: start.min(end), end: start.max(end) })
}

fn next_val(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("missing value for option '{flag}'"))
}

pub fn parse_gffread(args: &[String]) -> Result<CliAction, String> {
    let mut out = GffreadArgs::default();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => return Ok(CliAction::PrintHelp("gffread")),
            "--version" => return Ok(CliAction::PrintVersion("gffread")),
            "--no-pseudo" => out.no_pseudo = true,
            "--merge" => out.merge = true,
            "--cluster-only" => out.cluster_only = true,
            "--force-exons" => out.force_exons = true,
            "--sort-alpha" => out.sort_alpha = true,
            "--sort-by" => out.sort_by = Some(PathBuf::from(next_val(args, &mut i, a)?)),
            "--bed" => { out.output_bed = true; out.output_gtf = false; }
            "--gtf" => { out.output_gtf = true; out.output_bed = false; }
            "--gff" => { out.output_gtf = false; out.output_bed = false; }
            "--device" => out.device = next_val(args, &mut i, a)?.to_ascii_lowercase(),
            "--gpu" => out.gpu_id = next_val(args, &mut i, a)?.parse().map_err(|_| "invalid --gpu id")?,
            "--simd" => out.simd = SimdLevel::parse(&next_val(args, &mut i, a)?)?,
            "--threads" => out.threads = next_val(args, &mut i, a)?.parse().map_err(|_| "invalid --threads")?,
            "-g" => out.genome = Some(PathBuf::from(next_val(args, &mut i, a)?)),
            "-s" => out.seq_info = Some(PathBuf::from(next_val(args, &mut i, a)?)),
            "-o" => out.out_gff = Some(next_val(args, &mut i, a)?),
            "-w" => out.out_exons_fa = Some(PathBuf::from(next_val(args, &mut i, a)?)),
            "-x" => out.out_cds_fa = Some(PathBuf::from(next_val(args, &mut i, a)?)),
            "-y" => out.out_prot_fa = Some(PathBuf::from(next_val(args, &mut i, a)?)),
            "-t" => {
                // Disambiguate numeric thread count vs string trackname? In upstream gffread -t is trackname;
                // accept --threads for threads and keep -t as trackname unless numeric? Better: keep -t strictly
                // upstream trackname when non-numeric, or if numeric and --threads wasn't set?
                let v = next_val(args, &mut i, a)?;
                if v.chars().all(|c| c.is_ascii_digit()) && !v.is_empty() {
                    out.threads = v.parse().unwrap_or(1).max(1);
                } else {
                    out.trackname = Some(v);
                }
            }
            "-m" => out.chr_replace = Some(PathBuf::from(next_val(args, &mut i, a)?)),
            "-d" => out.dupinfo = Some(PathBuf::from(next_val(args, &mut i, a)?)),
            "-i" => out.max_intron = Some(next_val(args, &mut i, a)?.parse().map_err(|_| "invalid -i maxintron")?),
            "-r" => out.range = Some(parse_range(&next_val(args, &mut i, a)?)?),
            s if s.starts_with("-o") && s.len() > 2 => out.out_gff = Some(s[2..].to_string()),
            s if s.starts_with("-w") && s.len() > 2 => out.out_exons_fa = Some(PathBuf::from(&s[2..])),
            s if s.starts_with("-x") && s.len() > 2 => out.out_cds_fa = Some(PathBuf::from(&s[2..])),
            s if s.starts_with("-y") && s.len() > 2 => out.out_prot_fa = Some(PathBuf::from(&s[2..])),
            s if s.starts_with("-g") && s.len() > 2 => out.genome = Some(PathBuf::from(&s[2..])),
            s if s.starts_with('-') && s.len() > 1 && !s.starts_with("--") => {
                for ch in s[1..].chars() {
                    match ch {
                        'R' => out.range_contained = true,
                        'U' => out.discard_single_exon = true,
                        'C' => out.coding_only = true,
                        'F' => out.full_attrs = true,
                        'G' => out.first_exon_attrs = true,
                        'A' => {}
                        'O' => out.non_transcript = true,
                        'V' => out.discard_inframe_stop = true,
                        'H' => out.adjust_phase = true,
                        'B' => out.check_opp_strand = true,
                        'N' => out.canonical_splice = true,
                        'J' => out.complete_cds = true,
                        'M' => out.merge = true,
                        'K' => out.collapse_contained = true,
                        'Q' => out.no_contain_restriction = true,
                        'E' => out.warn_dups = true,
                        'D' => out.decode_url = true,
                        'Z' => out.merge_close_exons = true,
                        'W' => out.write_exon_coords = true,
                        'L' => { out.ensembl_gtf_to_gff3 = true; out.full_attrs = true; }
                        'T' => { out.output_gtf = true; out.output_bed = false; }
                        _ => return Err(format!("invalid argument '-{ch}'")),
                    }
                }
            }
            s if s.starts_with("--") => {
                return Err(format!("invalid argument '{s}'"));
            }
            pos => {
                if out.input.is_empty() {
                    out.input = pos.to_string();
                } else {
                    return Err(format!("unexpected extra positional argument '{pos}'"));
                }
            }
        }
        i += 1;
    }
    if out.input.is_empty() {
        return Err("no input GFF/GTF file provided".into());
    }
    if !matches!(out.device.as_str(), "cpu" | "gpu" | "auto") {
        return Err(format!("invalid --device '{}' (expected cpu|gpu|auto)", out.device));
    }
    Ok(CliAction::Gffread(out))
}

pub fn parse_cuffcompare(args: &[String]) -> Result<CliAction, String> {
    let mut out = CuffcompareArgs::default();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => return Ok(CliAction::PrintHelp("cuffcompare")),
            "--version" => return Ok(CliAction::PrintVersion("cuffcompare")),
            "--device" => out.device = next_val(args, &mut i, a)?.to_ascii_lowercase(),
            "--gpu" => out.gpu_id = next_val(args, &mut i, a)?.parse().map_err(|_| "invalid --gpu id")?,
            "--simd" => out.simd = SimdLevel::parse(&next_val(args, &mut i, a)?)?,
            "-t" | "--threads" => out.threads = next_val(args, &mut i, a)?.parse().map_err(|_| "invalid --threads")?,
            "-r" => out.ref_gff = Some(PathBuf::from(next_val(args, &mut i, a)?)),
            "-i" => out.input_list = Some(PathBuf::from(next_val(args, &mut i, a)?)),
            "-o" => out.out_prefix = next_val(args, &mut i, a)?,
            "-p" => out.cprefix = next_val(args, &mut i, a)?,
            "-e" => out.exon_tol = next_val(args, &mut i, a)?.parse().map_err(|_| "invalid -e")?,
            "-d" => out.tss_tol = next_val(args, &mut i, a)?.parse().map_err(|_| "invalid -d")?,
            "-s" => { let _ = next_val(args, &mut i, a)?; }
            "-R" => out.sn_corr = true,
            "-Q" => out.sp_corr = true,
            "-M" => out.discard_single_exon_both = true,
            "-N" => out.discard_single_exon_ref = true,
            "-C" => out.include_contained = true,
            "-F" => out.keep_5p_redundant = true,
            "-G" => out.generic_gff = true,
            "-T" => out.no_tmap_refmap = true,
            "-V" => out.verbose = true,
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(format!("Invalid argument: {s}"));
            }
            pos => out.inputs.push(pos.to_string()),
        }
        i += 1;
    }
    if out.inputs.is_empty() && out.input_list.is_none() {
        return Err("no input GTF/GFF files provided".into());
    }
    Ok(CliAction::Cuffcompare(out))
}

pub const GFFREAD_HELP: &str = "\
Usage:
gffread <input_gff> [-g <genomic_seqs_fasta> | <dir>] [-s <seq_info.fsize>]
 [-o <outfile.gff>] [-t <trackname>] [-r [[<strand>]<chr>:]<start>..<end> [-R]]
 [-CTVNJMKQAFGUBHZWTOLE] [-w <exons.fa>] [-x <cds.fa>] [-y <tr_cds.fa>]
 [-i <maxintron>] [--bed|--gtf|--gff] [--sort-alpha] [--sort-by <file>]
 [--device cpu|gpu|auto] [--gpu 0] [--simd auto|avx512|avx2|scalar] [--threads N]
";

pub const CUFFCOMPARE_HELP: &str = "\
cuffcompare v2.2.1 (gffread-fast 0.1.0)
Usage:
cuffcompare [-r <reference_mrna.gtf>] [-R] [-Q] [-T] [-V] [-C] [-M] [-N]
 [-o <outprefix>] [-p <cprefix>] [-e <exon_tol>] [-d <tss_tol>]
 {-i <input_gtf_list> | <input1.gtf> [<input2.gtf> ...]}
";
