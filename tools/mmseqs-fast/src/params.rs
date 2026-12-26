//! Parameters shared by search and clustering (MMseqs2 18-8cc5c names and defaults).

#[derive(Clone, Debug)]
pub struct Params {
    // general
    pub threads: usize,
    pub verbosity: u8,
    /// "cpu" (default, pure CPU), "gpu" (require CUDA), "auto" (GPU when beneficial)
    pub device: String,
    // prefilter
    pub sensitivity: f32,
    pub kmer_size: usize, // 0 = auto
    pub max_seqs: usize,
    pub min_ungapped_score: i32,
    pub comp_bias_corr: bool,
    pub comp_bias_corr_scale: f32,
    pub mask: bool,
    pub mask_prob: f64,
    pub mask_lower_case: bool,
    pub spaced_kmer: bool,
    pub exact_kmer_matching: bool,
    /// 0 = k-mer, 1 = ungapped (exhaustive), 2 = exhaustive (no prefilter)
    pub prefilter_mode: u8,
    // alignment
    pub evalue: f64,
    pub cov: f32,
    pub cov_mode: u8,
    pub min_seq_id: f32,
    pub seq_id_mode: u8,
    pub alignment_mode: u8,
    pub alignment_output_mode: u8,
    pub gap_open: i32,
    pub gap_extend: i32,
    pub max_accept: usize,
    pub max_rejected: usize,
    pub min_aln_len: usize,
    pub alt_alignment: usize,
    pub score_bias: f32,
    pub add_backtrace: bool,
    // clustering
    pub cluster_mode: u8,
    pub cluster_steps: usize,
    pub single_step_clustering: bool,
    pub cluster_reassign: bool,
    pub kmer_per_seq: usize,
    pub kmer_per_seq_scale: f32,
    pub similarity_type: u8,
    pub rescore_mode: u8,
    pub filter_hits: bool,
    pub hash_shift: u32,
    // linsearch
    /// The implicit easy-linsearch target index uses masking independently of the query.
    pub linsearch_target_mask: bool,
    pub pick_n_sim_kmer: usize,
    pub result_direction: u8,
    // output
    pub format_mode: u8,
    pub format_output: Option<String>,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
            verbosity: 3,
            device: "cpu".into(),
            sensitivity: 4.0,
            kmer_size: 0,
            max_seqs: 300,
            min_ungapped_score: 15,
            comp_bias_corr: true,
            comp_bias_corr_scale: 1.0,
            mask: true,
            mask_prob: 0.9,
            mask_lower_case: false,
            spaced_kmer: true,
            exact_kmer_matching: false,
            prefilter_mode: 0,
            evalue: 0.001,
            cov: 0.0,
            cov_mode: 0,
            min_seq_id: 0.0,
            seq_id_mode: 0,
            alignment_mode: 0,
            alignment_output_mode: 0,
            gap_open: 11,
            gap_extend: 1,
            max_accept: i32::MAX as usize,
            max_rejected: i32::MAX as usize,
            min_aln_len: 0,
            alt_alignment: 0,
            score_bias: 0.0,
            add_backtrace: false,
            cluster_mode: 0,
            cluster_steps: 3,
            single_step_clustering: false,
            cluster_reassign: false,
            kmer_per_seq: 21,
            kmer_per_seq_scale: 0.0,
            similarity_type: 2,
            rescore_mode: 0,
            filter_hits: false,
            hash_shift: 67,
            linsearch_target_mask: false,
            pick_n_sim_kmer: 1,
            result_direction: 1,
            format_mode: 0,
            format_output: None,
        }
    }
}

impl Params {
    /// Defaults applied by `mmseqs easy-search` on top of the global defaults.
    pub fn easy_search() -> Self {
        Params { sensitivity: 5.7, alignment_mode: 3, ..Default::default() }
    }

    /// Stock easy-linsearch builds a spaced, masked target index. Its query
    /// inherits the spacing, but masking stays off unless explicitly requested.
    pub fn easy_linsearch() -> Self {
        Params { spaced_kmer: true, linsearch_target_mask: true, ..Self::linsearch() }
    }

    /// Ordinary DB-mode linsearch with a default createlinindex index.
    pub fn linsearch() -> Self {
        Params {
            alignment_mode: 3,
            // Stock kmersearch has no per-query top-300 cutoff. A positive
            // --max-seqs can still opt into the previous FastBio limit.
            max_seqs: 0,
            spaced_kmer: false,
            mask: false,
            kmer_size: 0,
            kmer_per_seq: 21,
            kmer_per_seq_scale: 0.0,
            hash_shift: 67,
            pick_n_sim_kmer: 1,
            result_direction: 1,
            ..Default::default()
        }
    }

}
