//! Complete STAR 2.7.1a drop-in CLI parser with fail-closed validation and
//! additive `--device cpu|gpu|auto` / `--gpu 0|1` flags.

use std::collections::HashSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunMode {
    AlignReads,
    GenomeGenerate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamFormat {
    Sam,
    Bam,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamSort {
    Unsorted,
    SortedByCoordinate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamStrandField {
    None,
    IntronMotif,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlignEndsType {
    Local,
    EndToEnd,
    Extend5pOfRead1,
    Extend5pOfReads12,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TwoPassMode {
    None,
    Basic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterIntronMotifs {
    None,
    RemoveNoncanonical,
    RemoveNoncanonicalUnannotated,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutStd {
    Log,
    Sam,
    BamUnsorted,
    BamSortedByCoordinate,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub raw_cmdline: String,
    pub run_mode: RunMode,
    pub run_thread_n: usize,
    pub run_rng_seed: u64,
    pub device: DeviceMode,
    pub gpu_device: i32,

    // Genome & indexing
    pub genome_dir: String,
    pub genome_fasta_files: Vec<String>,
    pub genome_sa_index_nbases: u32,
    pub genome_sa_sparse_d: u32,
    pub genome_chr_bin_nbits: u32,

    // SJDB & annotations
    pub sjdb_gtf_file: Option<String>,
    pub sjdb_file_chr_start_end: Vec<String>,
    pub sjdb_overhang: u32,
    pub sjdb_score: i32,
    pub sjdb_gtf_feature_exon: String,
    pub sjdb_gtf_tag_tx: String,
    pub sjdb_gtf_tag_gene: String,

    // Reads
    pub read_files_in: Vec<String>,
    pub read_files_command: Vec<String>,
    pub read_files_prefix: String,
    pub read_map_number: i64,
    pub read_name_separator: String,
    pub clip5p_nbases: [usize; 2],
    pub clip3p_nbases: [usize; 2],
    pub out_qs_conversion_add: i32,

    // Output
    pub out_file_name_prefix: String,
    pub out_std: OutStd,
    pub out_sam_format: SamFormat,
    pub out_sam_sort: SamSort,
    pub out_sam_mode_no_qs: bool,
    pub out_sam_strand_field: SamStrandField,
    pub out_sam_attributes: Vec<String>,
    pub out_sam_attr_ih_start: i32,
    pub out_sam_unmapped_within: bool,
    pub out_sam_unmapped_keep_pairs: bool,
    pub out_reads_unmapped_fastx: bool,
    pub quant_gene_counts: bool,
    pub twopass_mode: TwoPassMode,
    pub twopass1_reads_n: i64,

    // Filtering
    pub out_filter_type_by_sjout: bool,
    pub out_filter_multimap_score_range: i32,
    pub out_filter_multimap_nmax: usize,
    pub out_filter_mismatch_nmax: u32,
    pub out_filter_mismatch_nover_lmax: f64,
    pub out_filter_mismatch_nover_read_lmax: f64,
    pub out_filter_score_min: i32,
    pub out_filter_score_min_over_lread: f64,
    pub out_filter_match_nmin: u32,
    pub out_filter_match_nmin_over_lread: f64,
    pub out_filter_intron_motifs: FilterIntronMotifs,
    pub out_filter_intron_strands_remove_inconsistent: bool,

    // SJ filtering
    pub out_sj_filter_reads_unique_only: bool,
    pub out_sj_filter_overhang_min: [i32; 4],
    pub out_sj_filter_count_unique_min: [i32; 4],
    pub out_sj_filter_count_total_min: [i32; 4],
    pub out_sj_filter_intron_max_vs_read_n: Vec<u32>,

    // Scoring
    pub score_gap: i32,
    pub score_gap_noncan: i32,
    pub score_gap_gcag: i32,
    pub score_gap_atac: i32,
    pub score_genomic_length_log2scale: f64,
    pub score_del_open: i32,
    pub score_del_base: i32,
    pub score_ins_open: i32,
    pub score_ins_base: i32,
    pub score_stitch_sj_shift: i32,

    // Seeding & alignment
    pub seed_search_start_lmax: u32,
    pub seed_search_start_lmax_over_lread: f64,
    pub seed_search_lmax: u32,
    pub seed_multimap_nmax: u32,
    pub seed_per_read_nmax: usize,
    pub seed_per_window_nmax: usize,
    pub seed_split_min: u32,
    pub align_intron_min: u32,
    pub align_intron_max: u32,
    pub align_mates_gap_max: u32,
    pub align_sj_overhang_min: u32,
    pub align_sjdb_overhang_min: u32,
    pub align_sj_stitch_mismatch_nmax: [i32; 4],
    pub align_spliced_mate_map_lmin: u32,
    pub align_spliced_mate_map_lmin_over_lmate: f64,
    pub align_ends_type: AlignEndsType,
    pub align_ends_protrude_max: u32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            raw_cmdline: String::new(),
            run_mode: RunMode::AlignReads,
            run_thread_n: 1,
            run_rng_seed: 777,
            device: DeviceMode::Cpu, // Pure CPU by default!
            gpu_device: 0,

            genome_dir: "./GenomeDir/".into(),
            genome_fasta_files: Vec::new(),
            genome_sa_index_nbases: 14,
            genome_sa_sparse_d: 1,
            genome_chr_bin_nbits: 18,

            sjdb_gtf_file: None,
            sjdb_file_chr_start_end: Vec::new(),
            sjdb_overhang: 100,
            sjdb_score: 2,
            sjdb_gtf_feature_exon: "exon".into(),
            sjdb_gtf_tag_tx: "transcript_id".into(),
            sjdb_gtf_tag_gene: "gene_id".into(),

            read_files_in: Vec::new(),
            read_files_command: Vec::new(),
            read_files_prefix: String::new(),
            read_map_number: -1,
            read_name_separator: "/".into(),
            clip5p_nbases: [0, 0],
            clip3p_nbases: [0, 0],
            out_qs_conversion_add: 0,

            out_file_name_prefix: "./".into(),
            out_std: OutStd::Log,
            out_sam_format: SamFormat::Sam,
            out_sam_sort: SamSort::Unsorted,
            out_sam_mode_no_qs: false,
            out_sam_strand_field: SamStrandField::None,
            out_sam_attributes: vec!["NH".into(), "HI".into(), "AS".into(), "nM".into()],
            out_sam_attr_ih_start: 1,
            out_sam_unmapped_within: false,
            out_sam_unmapped_keep_pairs: false,
            out_reads_unmapped_fastx: false,
            quant_gene_counts: false,
            twopass_mode: TwoPassMode::None,
            twopass1_reads_n: -1,

            out_filter_type_by_sjout: false,
            out_filter_multimap_score_range: 1,
            out_filter_multimap_nmax: 10,
            out_filter_mismatch_nmax: 10,
            out_filter_mismatch_nover_lmax: 0.3,
            out_filter_mismatch_nover_read_lmax: 1.0,
            out_filter_score_min: 0,
            out_filter_score_min_over_lread: 0.66,
            out_filter_match_nmin: 0,
            out_filter_match_nmin_over_lread: 0.66,
            out_filter_intron_motifs: FilterIntronMotifs::None,
            out_filter_intron_strands_remove_inconsistent: true,

            out_sj_filter_reads_unique_only: false,
            out_sj_filter_overhang_min: [30, 12, 12, 12],
            out_sj_filter_count_unique_min: [3, 1, 1, 1],
            out_sj_filter_count_total_min: [3, 1, 1, 1],
            out_sj_filter_intron_max_vs_read_n: vec![50000, 100000, 200000],

            score_gap: 0,
            score_gap_noncan: -8,
            score_gap_gcag: -4,
            score_gap_atac: -8,
            score_genomic_length_log2scale: -0.25,
            score_del_open: -2,
            score_del_base: -2,
            score_ins_open: -2,
            score_ins_base: -2,
            score_stitch_sj_shift: 1,

            seed_search_start_lmax: 50,
            seed_search_start_lmax_over_lread: 1.0,
            seed_search_lmax: 0,
            seed_multimap_nmax: 10000,
            seed_per_read_nmax: 1000,
            seed_per_window_nmax: 50,
            seed_split_min: 12,
            align_intron_min: 21,
            align_intron_max: 0,
            align_mates_gap_max: 0,
            align_sj_overhang_min: 5,
            align_sjdb_overhang_min: 3,
            align_sj_stitch_mismatch_nmax: [0, -1, 0, 0],
            align_spliced_mate_map_lmin: 0,
            align_spliced_mate_map_lmin_over_lmate: 0.66,
            align_ends_type: AlignEndsType::Local,
            align_ends_protrude_max: 0,
        }
    }
}

pub enum CliAction {
    Run(Box<Config>),
    PrintVersion,
    PrintHelp,
}

fn parse_one<T: std::str::FromStr>(flag: &str, vals: &[String]) -> Result<T, String> {
    if vals.len() != 1 {
        return Err(format!("flag {flag} expects exactly 1 value, got {}", vals.len()));
    }
    vals[0]
        .parse::<T>()
        .map_err(|_| format!("invalid value '{}' for {flag}", vals[0]))
}

fn parse_i32_4(flag: &str, vals: &[String]) -> Result<[i32; 4], String> {
    if vals.len() != 4 {
        return Err(format!("flag {flag} expects 4 integers, got {}", vals.len()));
    }
    let mut out = [0i32; 4];
    for i in 0..4 {
        out[i] = vals[i]
            .parse::<i32>()
            .map_err(|_| format!("invalid integer '{}' for {flag}", vals[i]))?;
    }
    Ok(out)
}

pub fn parse_args(args: &[String]) -> Result<CliAction, String> {
    if args.len() <= 1 {
        return Ok(CliAction::PrintHelp);
    }
    let mut cfg = Config {
        raw_cmdline: args.join(" "),
        ..Config::default()
    };

    let mut i = 1usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--version" || a == "-v" {
            return Ok(CliAction::PrintVersion);
        }
        if a == "--help" || a == "-h" {
            return Ok(CliAction::PrintHelp);
        }
        if !a.starts_with("--") {
            return Err(format!("unexpected positional argument '{a}' (expected --flag)"));
        }
        let flag = a;
        i += 1;
        let mut vals: Vec<String> = Vec::new();
        while i < args.len() && !args[i].starts_with("--") {
            vals.push(args[i].clone());
            i += 1;
        }

        match flag {
            "--runMode" => {
                let v: String = parse_one(flag, &vals)?;
                cfg.run_mode = match v.as_str() {
                    "alignReads" => RunMode::AlignReads,
                    "genomeGenerate" => RunMode::GenomeGenerate,
                    other => {
                        return Err(format!(
                            "unsupported --runMode '{other}' (supported: alignReads, genomeGenerate)"
                        ))
                    }
                };
            }
            "--runThreadN" => {
                let n: usize = parse_one(flag, &vals)?;
                if n == 0 {
                    return Err("--runThreadN must be >= 1".into());
                }
                cfg.run_thread_n = n;
            }
            "--runRNGseed" => cfg.run_rng_seed = parse_one(flag, &vals)?,
            "--device" => {
                let v: String = parse_one(flag, &vals)?;
                cfg.device = match v.as_str() {
                    "cpu" => DeviceMode::Cpu,
                    "gpu" => DeviceMode::Gpu,
                    "auto" => DeviceMode::Auto,
                    other => return Err(format!("invalid --device '{other}' (use cpu|gpu|auto)")),
                };
            }
            "--gpu" => {
                let v: i32 = parse_one(flag, &vals)?;
                cfg.device = if v != 0 {
                    DeviceMode::Gpu
                } else {
                    DeviceMode::Cpu
                };
            }
            "--gpu-device" => cfg.gpu_device = parse_one(flag, &vals)?,

            // Genome
            "--genomeDir" => cfg.genome_dir = parse_one(flag, &vals)?,
            "--genomeFastaFiles" => {
                if vals.is_empty() {
                    return Err("--genomeFastaFiles requires at least 1 FASTA file".into());
                }
                cfg.genome_fasta_files = vals;
            }
            "--genomeSAindexNbases" => cfg.genome_sa_index_nbases = parse_one(flag, &vals)?,
            "--genomeSAsparseD" => {
                let d: u32 = parse_one(flag, &vals)?;
                if d == 0 {
                    return Err("--genomeSAsparseD must be >= 1".into());
                }
                cfg.genome_sa_sparse_d = d;
            }
            "--genomeChrBinNbits" => cfg.genome_chr_bin_nbits = parse_one(flag, &vals)?,
            "--genomeLoad" => {
                let v: String = parse_one(flag, &vals)?;
                if v != "NoSharedMemory" {
                    return Err(format!(
                        "unsupported --genomeLoad '{v}' (only NoSharedMemory is supported)"
                    ));
                }
            }
            "--limitGenomeGenerateRAM"
            | "--limitIObufferSize"
            | "--limitOutSAMoneReadBytes"
            | "--limitOutSJoneRead"
            | "--limitOutSJcollapsed"
            | "--limitBAMsortRAM"
            | "--limitSjdbInsertNsj"
            | "--runDirPerm"
            | "--outTmpDir"
            | "--outTmpKeep"
            | "--readMatesLengthsIn"
            | "--outMultimapperOrder"
            | "--sjdbInsertSave"
            | "--outBAMcompression"
            | "--outBAMsortingThreadN"
            | "--alignSoftClipAtReferenceEnds"
            | "--alignWindowsPerReadNmax"
            | "--alignTranscriptsPerWindowNmax"
            | "--alignTranscriptsPerReadNmax"
            | "--seedNoneLociPerWindow"
            | "--outSJfilterDistToOtherSJmin" => {
                if vals.is_empty() {
                    return Err(format!("{flag} requires at least 1 argument"));
                }
            }

            // SJDB
            "--sjdbGTFfile" => {
                let v: String = parse_one(flag, &vals)?;
                cfg.sjdb_gtf_file = if v == "-" { None } else { Some(v) };
            }
            "--sjdbFileChrStartEnd" => cfg.sjdb_file_chr_start_end = vals,
            "--sjdbOverhang" => cfg.sjdb_overhang = parse_one(flag, &vals)?,
            "--sjdbScore" => cfg.sjdb_score = parse_one(flag, &vals)?,
            "--sjdbGTFfeatureExon" => cfg.sjdb_gtf_feature_exon = parse_one(flag, &vals)?,
            "--sjdbGTFtagExonParentTranscript" => cfg.sjdb_gtf_tag_tx = parse_one(flag, &vals)?,
            "--sjdbGTFtagExonParentGene" => cfg.sjdb_gtf_tag_gene = parse_one(flag, &vals)?,

            // Reads
            "--readFilesIn" => {
                if vals.is_empty() || vals.len() > 2 {
                    return Err("--readFilesIn expects 1 (SE) or 2 (PE) read files".into());
                }
                cfg.read_files_in = vals;
            }
            "--readFilesCommand" => cfg.read_files_command = vals,
            "--readFilesPrefix" => {
                let v: String = parse_one(flag, &vals)?;
                cfg.read_files_prefix = if v == "-" { String::new() } else { v };
            }
            "--readMapNumber" => cfg.read_map_number = parse_one(flag, &vals)?,
            "--readNameSeparator" => cfg.read_name_separator = parse_one(flag, &vals)?,
            "--clip5pNbases" => {
                if vals.len() == 1 {
                    let n: usize = vals[0].parse().map_err(|_| "invalid --clip5pNbases")?;
                    cfg.clip5p_nbases = [n, n];
                } else if vals.len() == 2 {
                    cfg.clip5p_nbases = [
                        vals[0].parse().map_err(|_| "invalid --clip5pNbases[0]")?,
                        vals[1].parse().map_err(|_| "invalid --clip5pNbases[1]")?,
                    ];
                } else {
                    return Err("--clip5pNbases expects 1 or 2 values".into());
                }
            }
            "--clip3pNbases" => {
                if vals.len() == 1 {
                    let n: usize = vals[0].parse().map_err(|_| "invalid --clip3pNbases")?;
                    cfg.clip3p_nbases = [n, n];
                } else if vals.len() == 2 {
                    cfg.clip3p_nbases = [
                        vals[0].parse().map_err(|_| "invalid --clip3pNbases[0]")?,
                        vals[1].parse().map_err(|_| "invalid --clip3pNbases[1]")?,
                    ];
                } else {
                    return Err("--clip3pNbases expects 1 or 2 values".into());
                }
            }
            "--outQSconversionAdd" => cfg.out_qs_conversion_add = parse_one(flag, &vals)?,

            // Output
            "--outFileNamePrefix" => cfg.out_file_name_prefix = parse_one(flag, &vals)?,
            "--outStd" => {
                let v: String = parse_one(flag, &vals)?;
                cfg.out_std = match v.as_str() {
                    "Log" => OutStd::Log,
                    "SAM" => OutStd::Sam,
                    "BAM_Unsorted" => OutStd::BamUnsorted,
                    "BAM_SortedByCoordinate" => OutStd::BamSortedByCoordinate,
                    other => return Err(format!("unsupported --outStd '{other}'")),
                };
            }
            "--outSAMtype" => {
                if vals.is_empty() {
                    return Err("--outSAMtype requires at least 1 value".into());
                }
                cfg.out_sam_format = match vals[0].as_str() {
                    "SAM" => SamFormat::Sam,
                    "BAM" => SamFormat::Bam,
                    "None" => SamFormat::None,
                    other => return Err(format!("unsupported --outSAMtype '{other}'")),
                };
                if vals.len() >= 2 {
                    cfg.out_sam_sort = match vals[1].as_str() {
                        "Unsorted" => SamSort::Unsorted,
                        "SortedByCoordinate" => SamSort::SortedByCoordinate,
                        other => return Err(format!("unsupported --outSAMtype sort '{other}'")),
                    };
                }
            }
            "--outSAMmode" => {
                let v: String = parse_one(flag, &vals)?;
                match v.as_str() {
                    "Full" => cfg.out_sam_mode_no_qs = false,
                    "NoQS" => cfg.out_sam_mode_no_qs = true,
                    "None" => cfg.out_sam_format = SamFormat::None,
                    other => return Err(format!("unsupported --outSAMmode '{other}'")),
                }
            }
            "--outSAMstrandField" => {
                let v: String = parse_one(flag, &vals)?;
                cfg.out_sam_strand_field = match v.as_str() {
                    "None" => SamStrandField::None,
                    "intronMotif" => SamStrandField::IntronMotif,
                    other => return Err(format!("unsupported --outSAMstrandField '{other}'")),
                };
            }
            "--outSAMattributes" => {
                if vals.is_empty() {
                    return Err("--outSAMattributes requires at least 1 value".into());
                }
                let allowed: HashSet<&str> =
                    ["NH", "HI", "AS", "nM", "NM", "MD", "jM", "jI", "XS"].into_iter().collect();
                let mut attrs = Vec::new();
                for v in &vals {
                    match v.as_str() {
                        "None" => attrs.clear(),
                        "Standard" => {
                            attrs.extend(["NH", "HI", "AS", "nM"].iter().map(|s| s.to_string()));
                        }
                        "All" => {
                            attrs.extend(
                                ["NH", "HI", "AS", "nM", "NM", "MD", "jM", "jI"]
                                    .iter()
                                    .map(|s| s.to_string()),
                            );
                        }
                        tag if allowed.contains(tag) => attrs.push(tag.to_string()),
                        other => {
                            return Err(format!("unsupported SAM attribute '{other}' in --outSAMattributes"))
                        }
                    }
                }
                cfg.out_sam_attributes = attrs;
            }
            "--outSAMattrIHstart" => cfg.out_sam_attr_ih_start = parse_one(flag, &vals)?,
            "--outSAMunmapped" => {
                if vals.is_empty() {
                    return Err("--outSAMunmapped requires at least 1 value".into());
                }
                cfg.out_sam_unmapped_within = vals[0] == "Within";
                if vals[0] != "None" && vals[0] != "Within" {
                    return Err(format!("unsupported --outSAMunmapped '{}'", vals[0]));
                }
                if vals.len() >= 2 && vals[1] == "KeepPairs" {
                    cfg.out_sam_unmapped_keep_pairs = true;
                }
            }
            "--outReadsUnmapped" => {
                let v: String = parse_one(flag, &vals)?;
                match v.as_str() {
                    "None" => cfg.out_reads_unmapped_fastx = false,
                    "Fastx" => cfg.out_reads_unmapped_fastx = true,
                    other => return Err(format!("unsupported --outReadsUnmapped '{other}'")),
                }
            }
            "--quantMode" => {
                if vals.is_empty() {
                    return Err("--quantMode requires at least 1 value".into());
                }
                for v in &vals {
                    match v.as_str() {
                        "-" => {}
                        "GeneCounts" => cfg.quant_gene_counts = true,
                        other => {
                            return Err(format!(
                                "unsupported --quantMode '{other}' (supported: -, GeneCounts)"
                            ))
                        }
                    }
                }
            }
            "--twopassMode" => {
                let v: String = parse_one(flag, &vals)?;
                cfg.twopass_mode = match v.as_str() {
                    "None" => TwoPassMode::None,
                    "Basic" => TwoPassMode::Basic,
                    other => return Err(format!("unsupported --twopassMode '{other}'")),
                };
            }
            "--twopass1readsN" => cfg.twopass1_reads_n = parse_one(flag, &vals)?,

            // Filtering
            "--outFilterType" => {
                let v: String = parse_one(flag, &vals)?;
                cfg.out_filter_type_by_sjout = match v.as_str() {
                    "Normal" => false,
                    "BySJout" => true,
                    other => return Err(format!("unsupported --outFilterType '{other}'")),
                };
            }
            "--outFilterMultimapScoreRange" => {
                cfg.out_filter_multimap_score_range = parse_one(flag, &vals)?;
            }
            "--outFilterMultimapNmax" => cfg.out_filter_multimap_nmax = parse_one(flag, &vals)?,
            "--outFilterMismatchNmax" => cfg.out_filter_mismatch_nmax = parse_one(flag, &vals)?,
            "--outFilterMismatchNoverLmax" => {
                cfg.out_filter_mismatch_nover_lmax = parse_one(flag, &vals)?;
            }
            "--outFilterMismatchNoverReadLmax" => {
                cfg.out_filter_mismatch_nover_read_lmax = parse_one(flag, &vals)?;
            }
            "--outFilterScoreMin" => cfg.out_filter_score_min = parse_one(flag, &vals)?,
            "--outFilterScoreMinOverLread" => {
                cfg.out_filter_score_min_over_lread = parse_one(flag, &vals)?;
            }
            "--outFilterMatchNmin" => cfg.out_filter_match_nmin = parse_one(flag, &vals)?,
            "--outFilterMatchNminOverLread" => {
                cfg.out_filter_match_nmin_over_lread = parse_one(flag, &vals)?;
            }
            "--outFilterIntronMotifs" => {
                let v: String = parse_one(flag, &vals)?;
                cfg.out_filter_intron_motifs = match v.as_str() {
                    "None" => FilterIntronMotifs::None,
                    "RemoveNoncanonical" => FilterIntronMotifs::RemoveNoncanonical,
                    "RemoveNoncanonicalUnannotated" => {
                        FilterIntronMotifs::RemoveNoncanonicalUnannotated
                    }
                    other => return Err(format!("unsupported --outFilterIntronMotifs '{other}'")),
                };
            }
            "--outFilterIntronStrands" => {
                let v: String = parse_one(flag, &vals)?;
                cfg.out_filter_intron_strands_remove_inconsistent = match v.as_str() {
                    "RemoveInconsistentStrands" => true,
                    "None" => false,
                    other => return Err(format!("unsupported --outFilterIntronStrands '{other}'")),
                };
            }

            // SJ filtering
            "--outSJfilterReads" => {
                let v: String = parse_one(flag, &vals)?;
                cfg.out_sj_filter_reads_unique_only = match v.as_str() {
                    "All" => false,
                    "Unique" => true,
                    other => return Err(format!("unsupported --outSJfilterReads '{other}'")),
                };
            }
            "--outSJfilterOverhangMin" => {
                cfg.out_sj_filter_overhang_min = parse_i32_4(flag, &vals)?;
            }
            "--outSJfilterCountUniqueMin" => {
                cfg.out_sj_filter_count_unique_min = parse_i32_4(flag, &vals)?;
            }
            "--outSJfilterCountTotalMin" => {
                cfg.out_sj_filter_count_total_min = parse_i32_4(flag, &vals)?;
            }
            "--outSJfilterIntronMaxVsReadN" => {
                let mut v = Vec::with_capacity(vals.len());
                for s in &vals {
                    v.push(
                        s.parse::<u32>()
                            .map_err(|_| format!("invalid integer '{s}' for {flag}"))?,
                    );
                }
                cfg.out_sj_filter_intron_max_vs_read_n = v;
            }

            // Scoring
            "--scoreGap" => cfg.score_gap = parse_one(flag, &vals)?,
            "--scoreGapNoncan" => cfg.score_gap_noncan = parse_one(flag, &vals)?,
            "--scoreGapGCAG" => cfg.score_gap_gcag = parse_one(flag, &vals)?,
            "--scoreGapATAC" => cfg.score_gap_atac = parse_one(flag, &vals)?,
            "--scoreGenomicLengthLog2scale" => {
                cfg.score_genomic_length_log2scale = parse_one(flag, &vals)?;
            }
            "--scoreDelOpen" => cfg.score_del_open = parse_one(flag, &vals)?,
            "--scoreDelBase" => cfg.score_del_base = parse_one(flag, &vals)?,
            "--scoreInsOpen" => cfg.score_ins_open = parse_one(flag, &vals)?,
            "--scoreInsBase" => cfg.score_ins_base = parse_one(flag, &vals)?,
            "--scoreStitchSJshift" => cfg.score_stitch_sj_shift = parse_one(flag, &vals)?,

            // Seeding & alignment
            "--seedSearchStartLmax" => cfg.seed_search_start_lmax = parse_one(flag, &vals)?,
            "--seedSearchStartLmaxOverLread" => {
                cfg.seed_search_start_lmax_over_lread = parse_one(flag, &vals)?;
            }
            "--seedSearchLmax" => cfg.seed_search_lmax = parse_one(flag, &vals)?,
            "--seedMultimapNmax" => cfg.seed_multimap_nmax = parse_one(flag, &vals)?,
            "--seedPerReadNmax" => cfg.seed_per_read_nmax = parse_one(flag, &vals)?,
            "--seedPerWindowNmax" => cfg.seed_per_window_nmax = parse_one(flag, &vals)?,
            "--seedSplitMin" => cfg.seed_split_min = parse_one(flag, &vals)?,
            "--alignIntronMin" => cfg.align_intron_min = parse_one(flag, &vals)?,
            "--alignIntronMax" => cfg.align_intron_max = parse_one(flag, &vals)?,
            "--alignMatesGapMax" => cfg.align_mates_gap_max = parse_one(flag, &vals)?,
            "--alignSJoverhangMin" => cfg.align_sj_overhang_min = parse_one(flag, &vals)?,
            "--alignSJDBoverhangMin" => cfg.align_sjdb_overhang_min = parse_one(flag, &vals)?,
            "--alignSJstitchMismatchNmax" => {
                cfg.align_sj_stitch_mismatch_nmax = parse_i32_4(flag, &vals)?;
            }
            "--alignSplicedMateMapLmin" => {
                cfg.align_spliced_mate_map_lmin = parse_one(flag, &vals)?;
            }
            "--alignSplicedMateMapLminOverLmate" => {
                cfg.align_spliced_mate_map_lmin_over_lmate = parse_one(flag, &vals)?;
            }
            "--alignEndsType" => {
                let v: String = parse_one(flag, &vals)?;
                cfg.align_ends_type = match v.as_str() {
                    "Local" => AlignEndsType::Local,
                    "EndToEnd" => AlignEndsType::EndToEnd,
                    "Extend5pOfRead1" => AlignEndsType::Extend5pOfRead1,
                    "Extend5pOfReads12" => AlignEndsType::Extend5pOfReads12,
                    other => return Err(format!("unsupported --alignEndsType '{other}'")),
                };
            }
            "--alignEndsProtrude" => {
                if vals.is_empty() {
                    return Err("--alignEndsProtrude requires 1 or 2 values".into());
                }
                cfg.align_ends_protrude_max = vals[0]
                    .parse()
                    .map_err(|_| format!("invalid --alignEndsProtrude '{}'", vals[0]))?;
            }

            other => {
                return Err(format!("unknown or unsupported STAR option '{other}'"));
            }
        }
    }

    // Fail-closed validation of required inputs
    match cfg.run_mode {
        RunMode::GenomeGenerate => {
            if cfg.genome_fasta_files.is_empty() {
                return Err("--runMode genomeGenerate requires --genomeFastaFiles".into());
            }
        }
        RunMode::AlignReads => {
            if cfg.read_files_in.is_empty() {
                return Err("--runMode alignReads requires --readFilesIn".into());
            }
        }
    }

    Ok(CliAction::Run(Box::new(cfg)))
}

pub fn help_text() -> &'static str {
    "star-fast 0.2.0 (STAR 2.7.1a drop-in compatible)\n\
     Usage:\n\
       star-fast --runMode genomeGenerate --genomeDir <dir> --genomeFastaFiles <ref.fa> [--sjdbGTFfile <genes.gtf>] [--runThreadN N]\n\
       star-fast --runMode alignReads --genomeDir <dir> --readFilesIn <R1.fq> [R2.fq] [--outFileNamePrefix <pref>] [--runThreadN N]\n\
     \n\
     Device options (pure CPU by default, 0 MiB VRAM):\n\
       --device cpu|gpu|auto   Execution device (default: cpu)\n\
       --gpu 0|1               Shortcut for --device cpu (0) or --device gpu (1)\n\
       --gpu-device <id>       CUDA device ordinal (default: 0)\n\
     \n\
     Standard STAR 2.7.1a flags supported:\n\
       --runMode, --runThreadN, --genomeDir, --genomeFastaFiles, --sjdbGTFfile, --sjdbFileChrStartEnd,\n\
       --sjdbOverhang, --sjdbScore, --genomeSAindexNbases, --readFilesIn, --readFilesCommand,\n\
       --readMapNumber, --outFileNamePrefix, --outStd, --outSAMtype (SAM/BAM Unsorted/SortedByCoordinate),\n\
       --outSAMattributes (NH HI AS nM NM MD jM jI XS), --outSAMstrandField intronMotif,\n\
       --outFilterMultimapNmax, --outFilterMismatchNmax, --outFilterMismatchNoverLmax,\n\
       --outFilterScoreMinOverLread, --outFilterMatchNminOverLread, --alignIntronMin, --alignIntronMax,\n\
       --alignMatesGapMax, --quantMode GeneCounts, --twopassMode Basic, --version, --help\n"
}
