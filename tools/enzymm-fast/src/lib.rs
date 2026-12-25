pub mod cuda_engine;
pub mod kabsch;
pub mod matcher;
pub mod output;
pub mod pack;
pub mod pdb;
pub mod template;

use anyhow::{bail, Result};
use cuda_engine::CudaEngine;
use matcher::{run_cpu_search, EvaluatedMatch, IgnoreChain, JessParams, PreparedLibrary};
use pdb::{load_molecules, Molecule};
use std::ffi::{c_char, c_int, CStr};
use std::path::{Path, PathBuf};
use template::{
    default_enzymm_template_dir, default_pack_path, load_templates_from_dir, ModelEnsemble,
    Template,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceMode {
    Auto,
    Cuda,
    Cpu,
}

pub struct EngineConfig {
    pub device: DeviceMode,
    pub gpu_id: i32,
    pub fixed_params: Option<JessParams>,
    pub ignore_chain: IgnoreChain,
    pub filter_matches: bool,
    pub skip_smaller_hits: bool,
    pub match_small_templates: bool,
}

pub struct EnzymmEngine {
    pub templates: Vec<Template>,
    pub ensemble: ModelEnsemble,
    pub prepared_lib: PreparedLibrary,
    pub cuda: Option<CudaEngine>,
    pub backend_label: String,
    pub config: EngineConfig,
}

impl EnzymmEngine {
    pub fn load_library(
        template_dir: Option<&Path>,
        pack_path: Option<&Path>,
        data_dir: Option<&Path>,
        with_annotations: bool,
    ) -> Result<(Vec<Template>, ModelEnsemble, String)> {
        if let Some(td) = template_dir {
            let (tpls, ens) = load_templates_from_dir(td, data_dir, with_annotations)?;
            return Ok((tpls, ens, format!("dir:{}", td.display())));
        }
        if let Some(pp) = pack_path {
            let (mut tpls, ens) = pack::load_pack(pp)?;
            if !with_annotations {
                for t in &mut tpls {
                    t.annotation = None;
                }
            }
            return Ok((tpls, ens, format!("pack:{}", pp.display())));
        }
        if let Some(dp) = default_pack_path() {
            let (mut tpls, ens) = pack::load_pack(&dp)?;
            if !with_annotations {
                for t in &mut tpls {
                    t.annotation = None;
                }
            }
            return Ok((tpls, ens, format!("pack:{}", dp.display())));
        }
        let td = default_enzymm_template_dir();
        let (tpls, ens) = load_templates_from_dir(&td, data_dir, with_annotations)?;
        Ok((tpls, ens, format!("dir:{}", td.display())))
    }

    pub fn new(
        templates: Vec<Template>,
        ensemble: ModelEnsemble,
        config: EngineConfig,
    ) -> Result<Self> {
        if let Some(fp) = config.fixed_params {
            if config.filter_matches && !ensemble.has_distance(fp.distance) {
                bail!(
                    "Filtering parameters only established for pairwise distances in 0.7, 0.8, ..., 2.0A (got {}). Use --unfiltered or a supported distance.",
                    fp.distance
                );
            }
        }
        let prepared_lib = PreparedLibrary::build(
            &templates,
            config.fixed_params,
            config.match_small_templates,
        );

        let cuda = match config.device {
            DeviceMode::Cpu => None,
            DeviceMode::Cuda => Some(CudaEngine::new(&prepared_lib, config.gpu_id)?),
            DeviceMode::Auto => CudaEngine::new(&prepared_lib, config.gpu_id).ok(),
        };

        let backend_label = if let Some(ref c) = cuda {
            format!(
                "cuda:{} ({:.1} GB VRAM)",
                c.device_name,
                (c.vram_bytes as f64) / 1e9
            )
        } else {
            format!(
                "cpu:{} ({} threads)",
                matcher::cpu_isa_name(),
                rayon::current_num_threads()
            )
        };

        Ok(Self {
            templates,
            ensemble,
            prepared_lib,
            cuda,
            backend_label,
            config,
        })
    }

    pub fn search(&mut self, molecules: &[Molecule]) -> Result<(Vec<Vec<EvaluatedMatch>>, usize)> {
        if let Some(ref mut cuda) = self.cuda {
            let batch_size = 512usize;
            if molecules.len() <= batch_size {
                return cuda.search_batch(
                    molecules,
                    &self.templates,
                    &self.prepared_lib,
                    &self.ensemble,
                    self.config.ignore_chain,
                    self.config.filter_matches,
                    self.config.skip_smaller_hits,
                );
            }
            let mut all_res = Vec::with_capacity(molecules.len());
            let mut total_ov = 0usize;
            for chunk in molecules.chunks(batch_size) {
                let (mut r, ov) = cuda.search_batch(
                    chunk,
                    &self.templates,
                    &self.prepared_lib,
                    &self.ensemble,
                    self.config.ignore_chain,
                    self.config.filter_matches,
                    self.config.skip_smaller_hits,
                )?;
                all_res.append(&mut r);
                total_ov += ov;
            }
            Ok((all_res, total_ov))
        } else {
            let res = run_cpu_search(
                molecules,
                &self.templates,
                &self.prepared_lib,
                &self.ensemble,
                self.config.ignore_chain,
                self.config.filter_matches,
                self.config.skip_smaller_hits,
            );
            Ok((res, 0))
        }
    }
}

/// C ABI entry point for Python ctypes / C callers (`libenzymm_fast.so`).
/// Runs enzymm-fast on a list of structure paths and writes standard EnzyMM TSV to `out_tsv`.
/// Returns number of matches written (>= 0) on success, or -1 on error.
///
/// # Safety
/// `file_paths` must point to `n_files` valid, null-terminated C strings, and `out_tsv` must be a
/// valid, null-terminated C string. If non-null, `pack_or_tpl_dir` must be a valid C string.
#[no_mangle]
pub unsafe extern "C" fn enzymm_fast_run_tsv(
    n_files: c_int,
    file_paths: *const *const c_char,
    out_tsv: *const c_char,
    pack_or_tpl_dir: *const c_char,
    device_mode: c_int, // 0=auto, 1=cuda, 2=cpu
    threads: c_int,
    conservation_cutoff: f64,
    unfiltered: c_int,
) -> c_int {
    if n_files <= 0 || file_paths.is_null() || out_tsv.is_null() {
        return -1;
    }
    if threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(threads as usize)
            .build_global();
    }

    let mut paths = Vec::with_capacity(n_files as usize);
    for i in 0..(n_files as usize) {
        let p = *file_paths.add(i);
        if p.is_null() {
            return -1;
        }
        match CStr::from_ptr(p).to_str() {
            Ok(s) => paths.push(PathBuf::from(s)),
            Err(_) => return -1,
        }
    }
    let out_str = match CStr::from_ptr(out_tsv).to_str() {
        Ok(s) => s,
        Err(_) => return -1,
    };
    let custom_path: Option<PathBuf> = if !pack_or_tpl_dir.is_null() {
        CStr::from_ptr(pack_or_tpl_dir)
            .to_str()
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
    } else {
        None
    };

    let (tpl_dir, pack_p) = match custom_path.as_deref() {
        Some(p) if p.is_dir() => (Some(p), None),
        Some(p) if p.is_file() => (None, Some(p)),
        _ => (None, None),
    };

    let device = match device_mode {
        1 => DeviceMode::Cuda,
        2 => DeviceMode::Cpu,
        _ => DeviceMode::Auto,
    };

    let res = (|| -> Result<usize> {
        let mols = load_molecules(&paths, conservation_cutoff, false, false, false)?;
        let (tpls, ens, _) = EnzymmEngine::load_library(tpl_dir, pack_p, None, true)?;
        let mut engine = EnzymmEngine::new(
            tpls,
            ens,
            EngineConfig {
                device,
                gpu_id: 0,
                fixed_params: None,
                ignore_chain: IgnoreChain::Residues,
                filter_matches: unfiltered == 0,
                skip_smaller_hits: false,
                match_small_templates: false,
            },
        )?;
        let (matches, _) = engine.search(&mols)?;
        output::write_results_tsv(
            Path::new(out_str),
            "enzymm_fast_run_tsv",
            &mols,
            &matches,
            &engine.templates,
            None,
            0,
        )
    })();

    match res {
        Ok(n) => n as c_int,
        Err(_) => -1,
    }
}
