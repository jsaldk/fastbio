use crate::matrices::ScoringMatrix;

pub const GAP_SYM: u8 = 30;
pub const GAP_OPEN: usize = 25;
pub const GAP_EXT: usize = 26;
pub const GAP_TERM_EXT: usize = 27;
pub const GAP_TERM_OPEN: usize = 28;
pub const UNKNOWN_SYMBOL: u8 = 22;
pub const NO_SYMBOLS: usize = 32;
pub const GUARD_SYM: u8 = 31;
pub const NO_AMINOACIDS: usize = 24;
pub const NO_VALID_AMINOACIDS: usize = 20;
pub const NO_AMINOACIDS_AND_GAPS: usize = 30;
pub const SCORE_INF: i64 = 1i64 << 62;
pub const COST_CAST_FACTOR: f64 = 1000.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceMode {
    Auto,
    Cuda,
    Cpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuideTreeMethod {
    Sl,
    Slink,
    Upgma,
    UpgmaModified,
    Nj,
    Imported,
}

impl GuideTreeMethod {
    pub fn from_name(s: &str) -> Result<Self, String> {
        match s {
            "sl" => Ok(Self::Sl),
            "slink" => Ok(Self::Slink),
            "upgma" => Ok(Self::Upgma),
            "upgma_modified" => Ok(Self::UpgmaModified),
            "nj" => Ok(Self::Nj),
            "import" => Ok(Self::Imported),
            _ => Err(format!("Error: Illegal guide tree method '{}'.", s)),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Sl => "single linkage (MST+Boruvka)",
            Self::Slink => "single linkage (SLINK)",
            Self::Upgma => "upgma",
            Self::UpgmaModified => "upgma_modified",
            Self::Nj => "nj",
            Self::Imported => "import",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuideTreeHeuristic {
    None,
    PartTree,
    MedoidTree,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistanceMeasure {
    IndelDivLcs,
    Indel075DivLcs,
}

impl DistanceMeasure {
    pub fn from_name(s: &str) -> Result<Self, String> {
        match s {
            "indel_div_lcs" => Ok(Self::IndelDivLcs),
            "indel075_div_lcs" => Ok(Self::Indel075DivLcs),
            _ => Err(format!("Error: Illegal pairwise distance measure '{}'.", s)),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::IndelDivLcs => "indel_div_lcs",
            Self::Indel075DivLcs => "indel075_div_lcs",
        }
    }

    pub fn c_mode(&self) -> i32 {
        match self {
            Self::IndelDivLcs => 0,
            Self::Indel075DivLcs => 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefineMode {
    On,
    Off,
    Auto,
}

impl RefineMode {
    pub fn from_name(s: &str) -> Result<Self, String> {
        match s {
            "on" => Ok(Self::On),
            "off" => Ok(Self::Off),
            "auto" => Ok(Self::Auto),
            _ => Err(format!("Error: Illegal refinement mode '{}'.", s)),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Off => "off",
            Self::Auto => "auto",
        }
    }
}

#[derive(Debug, Clone)]
pub struct MedoidParams {
    pub num_seeds: usize,
    pub sample_size: usize,
    pub num_evaluations: usize,
    pub threshold: usize,
    pub cluster_fraction: f32,
    pub cluster_iters: usize,
}

impl Default for MedoidParams {
    fn default() -> Self {
        Self {
            num_seeds: 100,
            sample_size: 2000,
            num_evaluations: 1,
            threshold: 2000,
            cluster_fraction: 0.1,
            cluster_iters: 2,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Params {
    pub matrix_type: ScoringMatrix,
    pub gap_open_base: f64,
    pub gap_ext_base: f64,
    pub gap_term_open_base: f64,
    pub gap_term_ext_base: f64,

    pub gap_open: i64,
    pub gap_ext: i64,
    pub gap_term_open: i64,
    pub gap_term_ext: i64,

    pub scaler_div: u32,
    pub scaler_log: u32,
    pub guided_alignment_radius: i32,

    pub enable_gap_rescaling: bool,
    pub enable_gap_optimization: bool,
    pub enable_total_score_calculation: bool,

    pub refinement_mode: RefineMode,
    pub n_refinements: usize,
    pub thr_refinement: usize,
    pub thr_internal_refinement: usize,

    pub gt_method: GuideTreeMethod,
    pub gt_heuristic: GuideTreeHeuristic,
    pub distance: DistanceMeasure,
    pub medoid: MedoidParams,

    pub guide_tree_in_file: Option<String>,
    pub export_distances: bool,
    pub export_tree: bool,
    pub generate_square_matrix: bool,
    pub calculate_pid: bool,
    pub keep_duplicates: bool,

    pub n_threads: usize,
    pub gzipped_output: bool,
    pub gzip_level: u32,
    pub remove_rare_columns: bool,
    pub rare_column_threshold: f32,

    pub verbose_mode: bool,
    pub very_verbose_mode: bool,
    pub profile_aligning: bool,

    pub input_file_name: String,
    pub input_file_name_2: Option<String>,
    pub output_file_name: String,

    pub device_mode: DeviceMode,
    pub gpu_id: i32,
    pub show_info: bool,
    pub show_version: bool,
    pub show_help: bool,
}

impl Default for Params {
    fn default() -> Self {
        let gap_open_base = 14.85;
        let gap_ext_base = 1.25;
        let gap_term_open_base = 0.66;
        let gap_term_ext_base = 0.66;
        Self {
            matrix_type: ScoringMatrix::Pfasum43,
            gap_open_base,
            gap_ext_base,
            gap_term_open_base,
            gap_term_ext_base,
            gap_open: (-COST_CAST_FACTOR * gap_open_base).round() as i64,
            gap_ext: (-COST_CAST_FACTOR * gap_ext_base).round() as i64,
            gap_term_open: (-COST_CAST_FACTOR * gap_term_open_base).round() as i64,
            gap_term_ext: (-COST_CAST_FACTOR * gap_term_ext_base).round() as i64,
            scaler_div: 7,
            scaler_log: 45,
            guided_alignment_radius: 50,
            enable_gap_rescaling: true,
            enable_gap_optimization: true,
            enable_total_score_calculation: true,
            refinement_mode: RefineMode::Auto,
            n_refinements: 100,
            thr_refinement: 1000,
            thr_internal_refinement: 0,
            gt_method: GuideTreeMethod::Sl,
            gt_heuristic: GuideTreeHeuristic::None,
            distance: DistanceMeasure::Indel075DivLcs,
            medoid: MedoidParams::default(),
            guide_tree_in_file: None,
            export_distances: false,
            export_tree: false,
            generate_square_matrix: false,
            calculate_pid: false,
            keep_duplicates: false,
            n_threads: 0,
            gzipped_output: false,
            gzip_level: 7,
            remove_rare_columns: false,
            rare_column_threshold: 1.0,
            verbose_mode: false,
            very_verbose_mode: false,
            profile_aligning: false,
            input_file_name: String::new(),
            input_file_name_2: None,
            output_file_name: String::new(),
            device_mode: DeviceMode::Auto,
            gpu_id: 0,
            show_info: false,
            show_version: false,
            show_help: false,
        }
    }
}

impl Params {
    pub fn adjust_for_n_seqs(&mut self, n_seqs: usize) {
        if self.gt_heuristic != GuideTreeHeuristic::None && n_seqs < self.medoid.threshold {
            self.gt_heuristic = GuideTreeHeuristic::None;
        }
        if self.enable_gap_rescaling {
            let mut gap_scaler = (n_seqs as f64 / self.scaler_log as f64).log2();
            if n_seqs < self.scaler_log as usize {
                gap_scaler = 1.0;
            } else {
                gap_scaler = 1.0 + (gap_scaler / self.scaler_div as f64);
            }
            self.gap_ext = (self.gap_ext as f64 * gap_scaler) as i64;
            self.gap_open = (self.gap_open as f64 * gap_scaler) as i64;
            self.gap_term_ext = (self.gap_term_ext as f64 * gap_scaler) as i64;
            self.gap_term_open = (self.gap_term_open as f64 * gap_scaler) as i64;
        }
    }

    pub fn parse(args: &[String]) -> Result<Self, String> {
        let mut p = Params::default();
        let mut i = 0;
        let mut positionals: Vec<String> = Vec::new();
        let mut sample_size_explicit = false;

        while i < args.len() {
            let arg = args[i].as_str();
            match arg {
                "-help" | "--help" | "-h" => {
                    p.show_help = true;
                    return Ok(p);
                }
                "--version" | "-V" => {
                    p.show_version = true;
                    return Ok(p);
                }
                "--info" => {
                    p.show_info = true;
                    return Ok(p);
                }
                "--device" => {
                    i += 1;
                    let v = args.get(i).ok_or("--device requires auto|cuda|cpu")?;
                    p.device_mode = match v.as_str() {
                        "auto" => DeviceMode::Auto,
                        "cuda" | "gpu" => DeviceMode::Cuda,
                        "cpu" => DeviceMode::Cpu,
                        _ => return Err(format!("Invalid --device '{}'", v)),
                    };
                }
                "--gpu-id" => {
                    i += 1;
                    let v = args.get(i).ok_or("--gpu-id requires an integer")?;
                    p.gpu_id = v.parse().map_err(|_| format!("Invalid --gpu-id '{}'", v))?;
                }
                "-t" => {
                    i += 1;
                    let v = args.get(i).ok_or("-t requires thread count")?;
                    p.n_threads = v.parse().map_err(|_| format!("Invalid -t '{}'", v))?;
                }
                "-v" => p.verbose_mode = true,
                "-vv" => {
                    p.verbose_mode = true;
                    p.very_verbose_mode = true;
                }
                "-gt" => {
                    i += 1;
                    let v = args.get(i).ok_or("-gt requires a method")?;
                    p.gt_method = GuideTreeMethod::from_name(v)?;
                    if p.gt_method == GuideTreeMethod::Imported {
                        i += 1;
                        let f = args.get(i).ok_or("-gt import requires a Newick file")?;
                        p.guide_tree_in_file = Some(f.clone());
                    }
                }
                "-dist" => {
                    i += 1;
                    let v = args.get(i).ok_or("-dist requires a measure")?;
                    p.distance = DistanceMeasure::from_name(v)?;
                }
                "-parttree" => p.gt_heuristic = GuideTreeHeuristic::PartTree,
                "-medoidtree" => p.gt_heuristic = GuideTreeHeuristic::MedoidTree,
                "-medoid_seeds" => {
                    i += 1;
                    p.medoid.num_seeds = args.get(i).ok_or("-medoid_seeds value")?.parse().map_err(|_| "bad -medoid_seeds")?;
                }
                "-medoid_threshold" | "-subtree_size" => {
                    i += 1;
                    p.medoid.threshold = args.get(i).ok_or("-medoid_threshold value")?.parse().map_err(|_| "bad -medoid_threshold")?;
                }
                "-medoid_sample" | "-sample_size" => {
                    i += 1;
                    p.medoid.sample_size = args.get(i).ok_or("-medoid_sample value")?.parse().map_err(|_| "bad -medoid_sample")?;
                    sample_size_explicit = true;
                }
                "-medoid_evals" => {
                    i += 1;
                    p.medoid.num_evaluations = args.get(i).ok_or("-medoid_evals value")?.parse().map_err(|_| "bad -medoid_evals")?;
                }
                "-cluster_fraction" => {
                    i += 1;
                    p.medoid.cluster_fraction = args.get(i).ok_or("-cluster_fraction value")?.parse().map_err(|_| "bad -cluster_fraction")?;
                }
                "-cluster_iters" => {
                    i += 1;
                    p.medoid.cluster_iters = args.get(i).ok_or("-cluster_iters value")?.parse().map_err(|_| "bad -cluster_iters")?;
                }
                "-gt_export" => p.export_tree = true,
                "-dist_export" => p.export_distances = true,
                "-square_matrix" => p.generate_square_matrix = true,
                "-pid" => p.calculate_pid = true,
                "-keep_duplicates" | "-keep-duplicates" => p.keep_duplicates = true,
                "-gz" => p.gzipped_output = true,
                "-gz_lev" | "-gz-lev" => {
                    i += 1;
                    let v: i32 = args.get(i).ok_or("-gz_lev value")?.parse().map_err(|_| "bad -gz_lev")?;
                    p.gzip_level = if (0..=9).contains(&v) { v as u32 } else { 7 };
                }
                "-trim_columns" => {
                    i += 1;
                    let v: f32 = args.get(i).ok_or("-trim_columns value")?.parse().map_err(|_| "bad -trim_columns")?;
                    if (0.0..1.0).contains(&v) {
                        p.remove_rare_columns = true;
                        p.rare_column_threshold = v;
                    }
                }
                "-refine_mode" => {
                    i += 1;
                    let v = args.get(i).ok_or("-refine_mode value")?;
                    p.refinement_mode = RefineMode::from_name(v)?;
                }
                "-r" => {
                    i += 1;
                    p.n_refinements = args.get(i).ok_or("-r value")?.parse().map_err(|_| "bad -r")?;
                }
                "-rt" => {
                    i += 1;
                    p.thr_refinement = args.get(i).ok_or("-rt value")?.parse().map_err(|_| "bad -rt")?;
                }
                "-ri" => {
                    i += 1;
                    p.thr_internal_refinement = args.get(i).ok_or("-ri value")?.parse().map_err(|_| "bad -ri")?;
                }
                "-sm" => {
                    i += 1;
                    let v = args.get(i).ok_or("-sm value")?;
                    p.matrix_type = ScoringMatrix::from_name(v)?;
                }
                "-go" => {
                    i += 1;
                    p.gap_open_base = args.get(i).ok_or("-go value")?.parse().map_err(|_| "bad -go")?;
                }
                "-ge" => {
                    i += 1;
                    p.gap_ext_base = args.get(i).ok_or("-ge value")?.parse().map_err(|_| "bad -ge")?;
                }
                "-tgo" => {
                    i += 1;
                    p.gap_term_open_base = args.get(i).ok_or("-tgo value")?.parse().map_err(|_| "bad -tgo")?;
                }
                "-tge" => {
                    i += 1;
                    p.gap_term_ext_base = args.get(i).ok_or("-tge value")?.parse().map_err(|_| "bad -tge")?;
                }
                "-gsd" => {
                    i += 1;
                    p.scaler_div = args.get(i).ok_or("-gsd value")?.parse().map_err(|_| "bad -gsd")?;
                }
                "-gsl" => {
                    i += 1;
                    p.scaler_log = args.get(i).ok_or("-gsl value")?.parse().map_err(|_| "bad -gsl")?;
                }
                "-dgr" => p.enable_gap_rescaling = false,
                "-dgo" => p.enable_gap_optimization = false,
                "-dsp" => p.enable_total_score_calculation = false,
                _ => positionals.push(args[i].clone()),
            }
            i += 1;
        }

        if !sample_size_explicit {
            p.medoid.sample_size = p.medoid.threshold;
        }

        if positionals.len() == 2 {
            p.input_file_name = positionals[0].clone();
            p.output_file_name = positionals[1].clone();
        } else if positionals.len() == 3 {
            p.input_file_name = positionals[0].clone();
            p.input_file_name_2 = Some(positionals[1].clone());
            p.output_file_name = positionals[2].clone();
            p.profile_aligning = true;
        } else {
            return Err("Usage: famsa-fast [options] <input_file> [<input_file_2>] <output_file>".to_string());
        }

        p.gap_open = (-COST_CAST_FACTOR * p.gap_open_base).round() as i64;
        p.gap_ext = (-COST_CAST_FACTOR * p.gap_ext_base).round() as i64;
        p.gap_term_open = (-COST_CAST_FACTOR * p.gap_term_open_base).round() as i64;
        p.gap_term_ext = (-COST_CAST_FACTOR * p.gap_term_ext_base).round() as i64;

        if p.n_threads == 0 {
            let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
            p.n_threads = (cpus / 2).max(1);
        }

        Ok(p)
    }
}
