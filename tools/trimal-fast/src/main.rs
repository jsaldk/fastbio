use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::process;

use trimal_fast::alignment::Alignment;
use trimal_fast::cli::{parse_args, print_help, print_version, Action, Config};
use trimal_fast::formats::{load_alignment, write_alignment, write_colnumbering, write_html_summary};
use trimal_fast::matrix::SimilarityMatrix;
use trimal_fast::simd::PairwiseIdentities;
use trimal_fast::stats::{print_sident, select_method, AutoMethod, ConservationStats, GapStats};
use trimal_fast::trim::{
    clean_clustering, clean_combined, clean_conservation, clean_gaps, clean_gappyout,
    clean_max_identity, clean_no_all_gaps, clean_spurious_seq, clean_strict, cut_point_clusters,
    remove_columns, remove_sequences, TrimOptions,
};
use trimal_fast::{simd_name, ComputeBackend, CpuSimdBackend};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match parse_args(&args) {
        Ok(Action::Help) => print_help(),
        Ok(Action::Version) => print_version(),
        Ok(Action::Info) => {
            println!(
                "trimal-fast {} (trimAl v1.4.rev15 compatible)\nsimd: {}\nrayon_threads: {}",
                env!("CARGO_PKG_VERSION"),
                simd_name(),
                rayon::current_num_threads()
            );
        }
        Ok(Action::Run(cfg)) => {
            if let Err(e) = run(*cfg) {
                eprintln!("\nERROR: {e}\n");
                process::exit(255);
            }
        }
        Err(e) => {
            eprintln!("\nERROR: {e}\n");
            process::exit(255);
        }
    }
}

struct LazyStats<'a> {
    orig: &'a Alignment,
    cfg: &'a Config,
    backend: &'a dyn ComputeBackend,
    gap_stats: Option<GapStats>,
    ident: Option<PairwiseIdentities>,
    sim_mat: Option<SimilarityMatrix>,
    cons_stats: Option<ConservationStats>,
}

impl<'a> LazyStats<'a> {
    fn new(orig: &'a Alignment, cfg: &'a Config, backend: &'a dyn ComputeBackend) -> Self {
        Self {
            orig,
            cfg,
            backend,
            gap_stats: None,
            ident: None,
            sim_mat: None,
            cons_stats: None,
        }
    }

    fn gap_stats(&mut self) -> &GapStats {
        let orig = self.orig;
        let gw = self.cfg.gap_window;
        self.gap_stats.get_or_insert_with(|| {
            let mut gs = GapStats::compute(orig);
            if gw > 0 {
                gs.apply_window(gw);
            }
            gs
        })
    }

    fn ident(&mut self, need_ident: bool) -> &PairwiseIdentities {
        let orig = self.orig;
        let backend = self.backend;
        if let Some(ref cur) = self.ident {
            if !need_ident || cur.ident.is_some() {
                return self.ident.as_ref().unwrap();
            }
        }
        self.ident = Some(backend.pairwise_identities(orig, need_ident));
        self.ident.as_ref().unwrap()
    }

    fn ensure_sim_mat(&mut self) -> Result<(), String> {
        if self.sim_mat.is_none() {
            let m = match &self.cfg.matrix_file {
                Some(p) => SimilarityMatrix::from_file(p)?,
                None => {
                    if self.orig.seq_type.is_protein() {
                        SimilarityMatrix::default_aa()
                    } else {
                        SimilarityMatrix::default_nt()
                    }
                }
            };
            self.sim_mat = Some(m);
        }
        Ok(())
    }

    fn ensure_cons_stats(&mut self) -> Result<(), String> {
        if self.cons_stats.is_none() {
            self.ensure_sim_mat()?;
            let _ = self.gap_stats();
            let need_id = self.cfg.sident || self.cfg.clusters.is_some() || self.cfg.max_identity.is_some();
            let _ = self.ident(need_id);
            let sm = self.sim_mat.as_ref().unwrap();
            let gs = self.gap_stats.as_ref().unwrap();
            let id = self.ident.as_ref().unwrap();
            let cs = ConservationStats::compute(
                self.backend,
                self.orig,
                sm,
                id,
                Some(&gs.gaps_window),
                self.cfg.sim_window,
            );
            self.cons_stats = Some(cs);
        }
        Ok(())
    }
}

fn run(cfg: Config) -> Result<(), String> {
    let backend = CpuSimdBackend;
    let orig = load_alignment(cfg.infile.as_deref())?;

    // Only build Rayon thread pool when work is large enough to benefit from parallelism.
    if orig.n_seqs() * orig.n_cols() >= 40_000 && orig.n_seqs() >= 128 {
        let auto_threads = std::thread::available_parallelism()
            .map(|n| n.get().min(16))
            .unwrap_or(4);
        let n_threads = cfg.threads.unwrap_or(auto_threads);
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .build_global();
    }

    let mut st = LazyStats::new(&orig, &cfg, &backend);

    let stats_count = [cfg.sgc, cfg.sgt, cfg.ssc, cfg.sst, cfg.sident]
        .iter()
        .filter(|&&b| b)
        .count();
    let mut stats_printed = 0usize;
    let stdout = io::stdout();
    let mut out_lock = BufWriter::with_capacity(256 * 1024, stdout.lock());

    if cfg.sgc {
        st.gap_stats()
            .print_sgc(&mut out_lock)
            .map_err(|e| e.to_string())?;
        stats_printed += 1;
        if stats_printed < stats_count {
            writeln!(out_lock).map_err(|e| e.to_string())?;
        }
    }
    if cfg.sgt {
        st.gap_stats()
            .print_sgt(&mut out_lock)
            .map_err(|e| e.to_string())?;
        stats_printed += 1;
        if stats_printed < stats_count {
            writeln!(out_lock).map_err(|e| e.to_string())?;
        }
    }
    if cfg.ssc || cfg.sst {
        st.ensure_cons_stats()?;
        let cs = st.cons_stats.as_ref().unwrap();
        if cfg.ssc {
            cs.print_ssc(&mut out_lock).map_err(|e| e.to_string())?;
            stats_printed += 1;
            if stats_printed < stats_count {
                writeln!(out_lock).map_err(|e| e.to_string())?;
            }
        }
        if cfg.sst {
            cs.print_sst(&mut out_lock).map_err(|e| e.to_string())?;
            stats_printed += 1;
            if stats_printed < stats_count {
                writeln!(out_lock).map_err(|e| e.to_string())?;
            }
        }
    }
    if cfg.sident {
        let id = st.ident(true);
        print_sident(&orig, id, &mut out_lock).map_err(|e| e.to_string())?;
        stats_printed += 1;
    }

    let opts = TrimOptions {
        complementary: cfg.complementary,
        terminal_only: cfg.terminal_only,
        keep_seqs: cfg.keep_seqs,
        block_size: cfg.block_size,
    };

    let mut trimmed = None;

    if cfg.nogaps {
        let gs = st.gap_stats();
        trimmed = Some(clean_gaps(&orig, gs, 0.0, 0.0, opts));
    } else if cfg.noallgaps {
        let gs = st.gap_stats();
        trimmed = Some(clean_no_all_gaps(&orig, gs, opts));
    } else if cfg.gappyout {
        let gs = st.gap_stats();
        trimmed = Some(clean_gappyout(&orig, gs, opts));
    } else if cfg.strict || cfg.strictplus {
        st.ensure_cons_stats()?;
        let gs = st.gap_stats.as_ref().unwrap();
        let cs = st.cons_stats.as_ref().unwrap();
        trimmed = Some(clean_strict(&orig, gs, cs, cfg.strictplus, opts));
    } else if cfg.automated1 {
        let need_id = cfg.sident || cfg.clusters.is_some() || cfg.max_identity.is_some();
        let method = select_method(st.ident(need_id));
        match method {
            AutoMethod::Gappyout => {
                let gs = st.gap_stats();
                trimmed = Some(clean_gappyout(&orig, gs, opts));
            }
            AutoMethod::Strict => {
                st.ensure_cons_stats()?;
                let gs = st.gap_stats.as_ref().unwrap();
                let cs = st.cons_stats.as_ref().unwrap();
                trimmed = Some(clean_strict(&orig, gs, cs, false, opts));
            }
        }
    }

    if let (Some(ro), Some(so)) = (cfg.res_overlap, cfg.seq_overlap) {
        trimmed = Some(clean_spurious_seq(&orig, ro, so, opts));
    }

    if let Some(sim_t) = cfg.sim_threshold {
        st.ensure_cons_stats()?;
        let gs = st.gap_stats.as_ref().unwrap();
        let cs = st.cons_stats.as_ref().unwrap();
        if let Some(gt) = cfg.gap_threshold {
            trimmed = Some(clean_combined(&orig, gs, cs, cfg.conserve, gt, sim_t, opts));
        } else {
            trimmed = Some(clean_conservation(&orig, gs, cs, cfg.conserve, sim_t, opts));
        }
    } else if let Some(gt) = cfg.gap_threshold {
        let gs = st.gap_stats();
        trimmed = Some(clean_gaps(&orig, gs, cfg.conserve, gt, opts));
    }

    if let Some(ref cols) = cfg.select_cols {
        if let Some(&(_, max_c)) = cols.last() {
            if max_c >= orig.n_cols() {
                return Err(
                    "This option only accepts integer numbers between 0 and the number of columns - 1."
                        .to_string(),
                );
            }
        }
        trimmed = Some(remove_columns(&orig, cols, opts));
    }

    if let Some(ref seqs) = cfg.select_seqs {
        if let Some(&(_, max_s)) = seqs.last() {
            if max_s >= orig.n_seqs() {
                return Err(
                    "This option only accepts integer numbers between 0 and the number of sequences - 1."
                        .to_string(),
                );
            }
        }
        trimmed = Some(remove_sequences(&orig, seqs, opts));
    }

    if let Some(max_id) = cfg.max_identity {
        // Combined statistics modes may already have the full matrix.
        trimmed = Some(if let Some(id) = st.ident.as_ref().filter(|id| id.ident.is_some()) {
            clean_clustering(&orig, id, max_id, opts)
        } else {
            clean_max_identity(&orig, max_id, opts)
        });
    } else if let Some(k) = cfg.clusters {
        if k > orig.n_seqs() {
            return Err(
                "The number of clusters from the alignment can not be larger than the number of sequences from that alignment."
                    .to_string(),
            );
        }
        let id = st.ident(true);
        let cut = cut_point_clusters(&orig, id, k);
        trimmed = Some(clean_clustering(&orig, id, cut, opts));
    }

    let final_aln = trimmed.unwrap_or_else(|| orig.clone());

    if let Some(ref html_path) = cfg.htmlout {
        write_html_summary(&orig, &final_aln, html_path)
            .map_err(|e| format!("cannot write HTML summary: {e}"))?;
    }

    let out_fmt = cfg.out_format.unwrap_or(final_aln.input_format);

    if let Some(ref out_path) = cfg.outfile {
        if final_aln.n_seqs() == 0 || final_aln.n_cols() == 0 {
            eprintln!("\nWARNING: Output alignment has not been generated. It is empty.\n");
        } else {
            let f = File::create(out_path)
                .map_err(|e| format!("cannot create '{}': {e}", out_path.display()))?;
            let mut bw = BufWriter::with_capacity(256 * 1024, f);
            write_alignment(&final_aln, out_fmt, cfg.short_names, cfg.keep_header, &mut bw)
                .map_err(|e| e.to_string())?;
        }
    } else if stats_printed == 0 {
        if final_aln.n_seqs() == 0 || final_aln.n_cols() == 0 {
            eprintln!("\nWARNING: Output alignment has not been generated. It is empty.\n");
        } else {
            write_alignment(
                &final_aln,
                out_fmt,
                cfg.short_names,
                cfg.keep_header,
                &mut out_lock,
            )
            .map_err(|e| e.to_string())?;
        }
    }

    if cfg.colnumbering {
        write_colnumbering(&final_aln, &mut out_lock).map_err(|e| e.to_string())?;
    }

    Ok(())
}
