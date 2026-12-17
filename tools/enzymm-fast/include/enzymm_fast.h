#ifndef ENZYMM_FAST_H
#define ENZYMM_FAST_H

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Run enzymm-fast on an array of PDB/.pdb.gz/mmCIF/.cif.gz file paths and write
 * an EnzyMM-compatible 30-column TSV to `out_tsv`.
 *
 * Arguments:
 *   n_files             Number of structure paths in `file_paths`
 *   file_paths          Array of NUL-terminated file paths
 *   out_tsv             Destination TSV path
 *   pack_or_tpl_dir     Optional .ezm pack path or template dir (NULL or "" for default)
 *   device_mode         0 = auto (CUDA if available else CPU), 1 = cuda, 2 = cpu
 *   threads             CPU threads (0 = auto)
 *   conservation_cutoff B-factor / pLDDT cutoff (0.0 = disabled)
 *   unfiltered          0 = apply logistic-regression filter (EnzyMM default), 1 = keep all
 *
 * Returns number of matches written (>= 0) on success, or -1 on error.
 */
int enzymm_fast_run_tsv(
    int n_files,
    const char *const *file_paths,
    const char *out_tsv,
    const char *pack_or_tpl_dir,
    int device_mode,
    int threads,
    double conservation_cutoff,
    int unfiltered
);

#ifdef __cplusplus
}
#endif

#endif /* ENZYMM_FAST_H */
