pub const REVISION_LEVEL: &str = "2.1";
pub const AMINO_ACID_CODES: &[u8] = b"ABCDEFGHIKLMNOPQRSTUVWXYZ-";
pub const MAX_AA: usize = 24; // AMINO_ACID_CODES.len() - 2
pub const NUMRES: usize = 32;
pub const GAP_POS1: u8 = 30; // NUMRES - 2 (gaps inserted by clustalw)
pub const GAP_POS2: u8 = 31; // NUMRES - 1 (gaps already in alignment)
pub const GAPCOL: usize = 32;
pub const LENCOL: usize = 33;
pub const INT_SCALE_FACTOR: i32 = 1000; // OS_UNIX
pub const MAXNAMES: usize = 150;
pub const MAXNAMESTODISPLAY: usize = 30;
pub const MINNAMESTODISPLAY: usize = 10;
pub const PAGEWIDTH: usize = 80;
pub const LINELENGTH: usize = 60;
pub const GCG_LINELENGTH: usize = 50;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputFormat {
    Clustal,
    Fasta,
    Gcg,
    Gde,
    Phylip,
    Pir,
    Nexus,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputOrder {
    Input,
    Aligned,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClusterAlg {
    Nj,
    Upgma,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IterationMode {
    None,
    Tree,
    Alignment,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BootstrapLabels {
    Branch,
    Node,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Align,
    AlignUseOldTree,
    GuideTreeOnly,
    TreeFromAlign,
    Bootstrap,
    Convert,
}

#[derive(Clone, Debug)]
pub struct UserParams {
    pub infile: String,
    pub outfile: String,
    pub newtree: String,
    pub usetree: String,
    pub stats_file: Option<String>,

    pub action: Action,
    pub output_format: OutputFormat,
    pub output_order: OutputOrder,
    pub cluster_alg: ClusterAlg,
    pub iteration: IterationMode,
    pub num_iterations: usize,

    pub dna_flag: bool,
    pub explicit_dna_flag: bool,
    pub quick_pair_align: bool,
    pub quiet: bool,

    // Gap parameters
    pub dna_gap_open: f32,
    pub dna_gap_ext: f32,
    pub aa_gap_open: f32,
    pub aa_gap_ext: f32,
    pub dna_pw_gap_open: f32,
    pub dna_pw_gap_ext: f32,
    pub aa_pw_gap_open: f32,
    pub aa_pw_gap_ext: f32,

    pub gap_open: f32,
    pub gap_ext: f32,
    pub pw_gap_open: f32,
    pub pw_gap_ext: f32,

    pub gap_dist: i32,
    pub divergence_cutoff: i32,
    pub hyd_residues: String,
    pub no_weights: bool,
    pub neg_matrix: bool,
    pub no_hyd_penalties: bool,
    pub no_var_penalties: bool,
    pub no_pref_penalties: bool,
    pub use_end_gaps: bool,
    pub end_gap_penalties: bool,
    pub transition_weight: f32,

    // Quicktree / Wilbur-Lipman parameters
    pub dna_ktup: i32,
    pub dna_window_gap: i32,
    pub dna_signif: i32,
    pub dna_window: i32,
    pub aa_ktup: i32,
    pub aa_window_gap: i32,
    pub aa_signif: i32,
    pub aa_window: i32,
    pub ktup: i32,
    pub window_gap: i32,
    pub signif: i32,
    pub window: i32,
    pub percent: bool,

    // Matrix selections
    pub matrix_name: String,
    pub pw_matrix_name: String,
    pub dna_matrix_name: String,
    pub pw_dna_matrix_name: String,

    // Tree / Bootstrap options
    pub kimura: bool,
    pub toss_gaps: bool,
    pub use_ambiguities: bool,
    pub boot_num_trials: usize,
    pub boot_ran_seed: u64,
    pub bootstrap_labels: BootstrapLabels,
    pub output_tree_clustal: bool,
    pub output_tree_phylip: bool,
    pub output_tree_distances: bool,
    pub output_tree_nexus: bool,
    pub output_pim: bool,
    pub distance_tree: bool,

    // Formatting options
    pub lowercase: bool,
    pub cl_seq_numbers: bool,
    pub seq_range: bool,
    pub range_from: i32,
    pub range_to: i32,
    pub max_allowed_seq_len: usize,

    // Parallelism extension
    pub threads: usize,
    pub threads_explicit: bool,
}

impl Default for UserParams {
    fn default() -> Self {
        let auto_threads = std::env::var("CLUSTALW_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get().min(16))
                    .unwrap_or(1)
            });

        Self {
            infile: String::new(),
            outfile: String::new(),
            newtree: String::new(),
            usetree: String::new(),
            stats_file: None,

            action: Action::Align,
            output_format: OutputFormat::Clustal,
            output_order: OutputOrder::Aligned,
            cluster_alg: ClusterAlg::Nj,
            iteration: IterationMode::None,
            num_iterations: 3,

            dna_flag: false,
            explicit_dna_flag: false,
            quick_pair_align: false,
            quiet: false,

            dna_gap_open: 15.0,
            dna_gap_ext: 6.66,
            aa_gap_open: 10.0,
            aa_gap_ext: 0.2,
            dna_pw_gap_open: 15.0,
            dna_pw_gap_ext: 6.66,
            aa_pw_gap_open: 10.0,
            aa_pw_gap_ext: 0.1,

            gap_open: 10.0,
            gap_ext: 0.2,
            pw_gap_open: 10.0,
            pw_gap_ext: 0.1,

            gap_dist: 4,
            divergence_cutoff: 30,
            hyd_residues: "GPSNDQEKR".to_string(),
            no_weights: false,
            neg_matrix: false,
            no_hyd_penalties: false,
            no_var_penalties: true,
            no_pref_penalties: false,
            use_end_gaps: false,
            end_gap_penalties: false,
            transition_weight: 0.5,

            dna_ktup: 2,
            dna_window_gap: 5,
            dna_signif: 4,
            dna_window: 4,
            aa_ktup: 1,
            aa_window_gap: 3,
            aa_signif: 5,
            aa_window: 5,
            ktup: 1,
            window_gap: 3,
            signif: 5,
            window: 5,
            percent: true,

            matrix_name: "gonnet".to_string(),
            pw_matrix_name: "gonnet".to_string(),
            dna_matrix_name: "iub".to_string(),
            pw_dna_matrix_name: "iub".to_string(),

            kimura: false,
            toss_gaps: false,
            use_ambiguities: false,
            boot_num_trials: 1000,
            boot_ran_seed: 111,
            bootstrap_labels: BootstrapLabels::Branch,
            output_tree_clustal: false,
            output_tree_phylip: true,
            output_tree_distances: false,
            output_tree_nexus: false,
            output_pim: false,
            distance_tree: true,

            lowercase: true,
            cl_seq_numbers: false,
            seq_range: false,
            range_from: -1,
            range_to: -1,
            max_allowed_seq_len: i32::MAX as usize,

            threads: auto_threads,
            threads_explicit: false,
        }
    }
}

impl UserParams {
    pub fn apply_type_params(&mut self) {
        if self.dna_flag {
            self.gap_open = self.dna_gap_open;
            self.gap_ext = self.dna_gap_ext;
            self.pw_gap_open = self.dna_pw_gap_open;
            self.pw_gap_ext = self.dna_pw_gap_ext;
            self.ktup = self.dna_ktup;
            self.window = self.dna_window;
            self.signif = self.dna_signif;
            self.window_gap = self.dna_window_gap;
        } else {
            self.gap_open = self.aa_gap_open;
            self.gap_ext = self.aa_gap_ext;
            self.pw_gap_open = self.aa_pw_gap_open;
            self.pw_gap_ext = self.aa_pw_gap_ext;
            self.ktup = self.aa_ktup;
            self.window = self.aa_window;
            self.signif = self.aa_signif;
            self.window_gap = self.aa_window_gap;
        }
    }
}

pub fn get_path_prefix(infile: &str) -> String {
    let bytes = infile.as_bytes();
    let mut dot_pos: Option<usize> = None;
    for i in (0..bytes.len()).rev() {
        if bytes[i] == b'/' {
            break;
        }
        if bytes[i] == b'.' {
            dot_pos = Some(i);
            break;
        }
    }
    match dot_pos {
        Some(i) => infile[..=i].to_string(),
        None => format!("{infile}."),
    }
}

pub fn res_index_aa(c: u8) -> Option<u8> {
    AMINO_ACID_CODES.iter().position(|&b| b == c).map(|p| p as u8)
}

pub fn aa_code(idx: u8) -> u8 {
    if (idx as usize) < AMINO_ACID_CODES.len() {
        AMINO_ACID_CODES[idx as usize]
    } else {
        b'-'
    }
}
