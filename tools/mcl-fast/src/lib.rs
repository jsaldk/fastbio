pub mod cli;
pub mod cluster;
pub mod matrix;
pub mod mcl;
pub mod simd;
pub mod transform;

use crate::cli::MclConfig;
use crate::cluster::extract_clusters;
use crate::matrix::{load_graph, prepare_stochastic_matrix};
use crate::mcl::{run_mcl, MclStats};

pub struct MclRunOutput {
    pub clusters: Vec<Vec<u32>>,
    pub labels: Option<Vec<String>>,
    pub n_nodes: usize,
    pub stats: MclStats,
    pub limit_matrix: Option<matrix::CscMatrix>,
}

pub fn execute_mcl(cfg: &MclConfig) -> Result<MclRunOutput, String> {
    let run_body = || -> Result<MclRunOutput, String> {
        let loaded = load_graph(cfg)?;
        let n_nodes = loaded.matrix.n;
        let labels = loaded.labels;
        if let Some(ref gpath) = cfg.write_graph {
            loaded
                .matrix
                .write_mci(gpath)
                .map_err(|e| format!("failed to write -write-graph '{}': {}", gpath, e))?;
        }

        let stoch = prepare_stochastic_matrix(&loaded.matrix, cfg)?;
        let orig_for_cc = if cfg.force_connected {
            Some(loaded.matrix)
        } else {
            drop(loaded.matrix);
            None
        };
        let (limit, stats) = run_mcl(stoch, cfg);
        let clusters = extract_clusters(
            &limit,
            orig_for_cc.as_ref(),
            cfg.overlap,
            cfg.force_connected,
            cfg.sort_mode,
        );

        Ok(MclRunOutput {
            clusters,
            labels,
            n_nodes,
            stats,
            limit_matrix: if cfg.write_limit { Some(limit) } else { None },
        })
    };

    if cfg.threads > 1 {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(cfg.threads)
            .build()
            .map_err(|e| format!("failed to initialize thread pool: {}", e))?;
        pool.install(run_body)
    } else {
        run_body()
    }
}
