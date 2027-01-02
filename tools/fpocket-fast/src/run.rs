//! One-structure fpocket pipeline and the batch driver.

use crate::alpha::{alpha_spheres, Vert};
use crate::params::{write_mode_for, Device, Params};
use crate::pdb::Structure;
use crate::pocket::*;
use crate::volume;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Order-preserving parallel map with an atomic work counter (workers block
/// only on `join`, never spin).
pub fn par_map<T: Sync, R: Send, F: Fn(usize, &T) -> R + Sync>(
    threads: usize,
    items: &[T],
    f: F,
) -> Vec<R> {
    let n = items.len();
    let t = threads.max(1).min(n.max(1));
    if t <= 1 || n <= 1 {
        return items.iter().enumerate().map(|(i, x)| f(i, x)).collect();
    }
    let next = AtomicUsize::new(0);
    let mut parts: Vec<Vec<(usize, R)>> = Vec::new();
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..t)
            .map(|_| {
                s.spawn(|| {
                    let mut out = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        out.push((i, f(i, &items[i])));
                    }
                    out
                })
            })
            .collect();
        for h in hs {
            parts.push(h.join().expect("worker panicked"));
        }
    });
    let mut slots: Vec<Option<R>> = (0..n).map(|_| None).collect();
    for part in parts {
        for (i, r) in part {
            slots[i] = Some(r);
        }
    }
    slots.into_iter().map(|r| r.unwrap()).collect()
}

pub struct Detection {
    pub pdb: Structure,
    pub verts: Vec<Vert>,
    pub pockets: Vec<Pocket>,
}

/// Monte-Carlo volume backend selected for this run.
pub trait McBackend: Sync {
    fn run(&self, batch: &volume::McBatch, threads: usize) -> Vec<Vec<u32>>;
    fn name(&self) -> String;
    /// Device memory held by the backend (0 for the CPU).
    fn device_bytes(&self) -> u64 {
        0
    }
}

pub struct CpuMc;
impl McBackend for CpuMc {
    fn run(&self, batch: &volume::McBatch, threads: usize) -> Vec<Vec<u32>> {
        let idx: Vec<usize> = (0..batch.jobs.len()).collect();
        par_map(threads, &idx, |_, &j| volume::run_batch_job_cpu(batch, j))
    }
    fn name(&self) -> String {
        format!("cpu-{}", volume::cpu_path())
    }
}

pub fn read_structure(path: &str, data: &[u8], keep_lig: bool, p: &Params) -> Option<Structure> {
    if crate::params::is_cif(path) {
        crate::cif::read_cif(data, keep_lig, p)
    } else {
        crate::pdb::read_pdb(data, keep_lig, p)
    }
}

/// fpocket `search_pocket` for one structure. Returns None when the input
/// cannot be read.
struct Prof {
    on: bool,
    t: std::time::Instant,
}
impl Prof {
    fn lap(&mut self, what: &str) {
        if self.on {
            eprintln!(
                "[profile] {:<14} {:8.2} ms",
                what,
                self.t.elapsed().as_secs_f64() * 1e3
            );
            self.t = std::time::Instant::now();
        }
    }
}

pub fn detect(
    path: &str,
    data: &[u8],
    p: &Params,
    threads: usize,
    mc: &dyn McBackend,
) -> Option<Detection> {
    let mut prof = Prof {
        on: std::env::var_os("FPOCKET_FAST_PROFILE").is_some(),
        t: std::time::Instant::now(),
    };
    let (mut pdb, wlig) = if !crate::params::is_cif(path) {
        crate::pdb::read_pdb_pair(data, p)?
    } else if threads > 1 {
        let (a, b) = std::thread::scope(|sc| {
            let h = sc.spawn(|| read_structure(path, data, true, p));
            let a = read_structure(path, data, false, p);
            (a, h.join().expect("reader thread panicked"))
        });
        (a?, b?)
    } else {
        (
            read_structure(path, data, false, p)?,
            read_structure(path, data, true, p)?,
        )
    };
    prof.lap("read");
    let mut verts = alpha_spheres(&pdb, p, threads);
    prof.lap("alpha_spheres");
    if std::env::var_os("FPOCKET_FAST_VDUMP").is_some() {
        for (i, v) in verts.iter().enumerate() {
            eprintln!(
                "V {} {:.6} {:.6} {:.6} {:.6} {} {:?}",
                i, v.x, v.y, v.z, v.ray, v.kind, v.neigh
            );
        }
    }
    let groups = cluster(&verts, p);
    let mut pockets = make_pockets(&verts, groups);
    prof.lap("cluster");
    if pockets.is_empty() {
        return Some(Detection {
            pdb,
            verts,
            pockets,
        });
    }
    // descriptors + ASA for every pocket (fpocket computes them before dropping)
    {
        let spans = ChainSpans::new(&wlig);
        let descs: Vec<Desc> = par_map(threads, &pockets, |_, pk| {
            let mut q = Pocket {
                verts: pk.verts.clone(),
                bary: pk.bary,
                ..Default::default()
            };
            base_descriptors(&mut q, &verts, &pdb, &wlig, &spans);
            q.desc
        });
        for (pk, d) in pockets.iter_mut().zip(descs) {
            pk.desc = d;
        }
    }
    prof.lap("descriptors");
    let asa: Vec<AsaResult> = {
        let ctx = AsaCtx::new(&pdb, &wlig);
        par_map(threads, &pockets, |_, pk| pocket_asa(&ctx, pk, &verts))
    };
    for (pk, r) in pockets.iter_mut().zip(asa.iter()) {
        let d = &mut pk.desc;
        d.surf_apol_vdw14 = r.surf[0];
        d.surf_pol_vdw14 = r.surf[1];
        d.surf_vdw14 = r.surf[2];
        d.surf_apol_vdw22 = r.surf[3];
        d.surf_pol_vdw22 = r.surf[4];
        d.surf_vdw22 = r.surf[5];
        d.n_abpa = r.n_abpa;
    }
    for r in &asa {
        apply_asa_updates(&mut pdb, r);
    }
    drop(asa);
    prof.lap("asa");
    normalize(&mut pockets);
    // volume and hull only matter for pockets that survive the drop
    pockets.retain(|pk| !is_dropped(pk, p));
    let jobs: Vec<volume::McJob> = pockets
        .iter()
        .map(|pk| {
            let tv: Vec<&Vert> = pk.verts.iter().map(|&i| &verts[i as usize]).collect();
            volume::make_job(
                &tv,
                p.nb_mcv_iter,
                p.seed ^ (pk.orig_index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            )
        })
        .collect();
    let hulls: Vec<f32> = par_map(threads, &pockets, |_, pk| {
        let tv: Vec<&Vert> = pk.verts.iter().map(|&i| &verts[i as usize]).collect();
        volume::convex_hull_volume(&tv)
    });
    prof.lap("hull");
    let mut batch = volume::McBatch::default();
    for j in &jobs {
        batch.push(j);
    }
    if prof.on {
        let ncell = batch.cell_start.len() - batch.jobs.len();
        let samples: u64 = batch.jobs.iter().map(|j| j.niter as u64 * 100).sum();
        eprintln!(
            "[profile] mc jobs={} samples={} cells={} binned={} mean_list={:.1}",
            batch.jobs.len(),
            samples,
            ncell,
            batch.sx.len(),
            batch.sx.len() as f64 / ncell.max(1) as f64
        );
    }
    let counts = mc.run(&batch, threads);
    prof.lap("mc_volume");
    for ((pk, h), (job, c)) in pockets
        .iter_mut()
        .zip(hulls)
        .zip(jobs.iter().zip(counts.iter()))
    {
        pk.desc.convex_hull_volume = h;
        pk.desc.volume = volume::finish_volume(job, c);
        pk.score = score_pocket(&pk.desc);
        pk.desc.drug_score = drug_score(&pk.desc);
    }
    sort_pockets_by_score(&mut pockets);
    prof.lap("score_sort");
    for (k, pk) in pockets.iter().enumerate() {
        for &vi in &pk.verts {
            verts[vi as usize].resid = (k + 1) as i32;
        }
    }
    Some(Detection {
        pdb,
        verts,
        pockets,
    })
}

pub struct DbResult {
    pub table: Vec<u8>,
    pub deferred: Option<(Detection, Vec<Vec<u32>>)>,
}

/// fpocket `process_pdb` for `-d` (database stdout) mode.
/// When `defer_files` is true (used when multiple batch entries share an output stem),
/// pocket files are deferred in `deferred` so the caller can write them in exact serial
/// input order while keeping pocket detection parallel.
pub fn process_db(
    path: &str,
    p: &Params,
    threads: usize,
    mc: &dyn McBackend,
    defer_files: bool,
) -> DbResult {
    if path.is_empty() || path.len() >= 300 {
        eprintln!("! Invalid length for the pdb file name. (Max: 300, Min 1)");
        return DbResult {
            table: Vec::new(),
            deferred: None,
        };
    }
    let data = match std::fs::read(path) {
        Ok(d) => d,
        Err(_) => {
            eprintln!("! File {} does not exist", path);
            eprintln!("! PDB reading failed!");
            return DbResult {
                table: Vec::new(),
                deferred: None,
            };
        }
    };
    let det = match detect(path, &data, p, threads, mc) {
        Some(d) => d,
        None => {
            eprintln!("! PDB reading failed!");
            return DbResult {
                table: Vec::new(),
                deferred: None,
            };
        }
    };
    let env: Vec<Vec<u32>> = surrounding_atoms_batch(&det.pdb, &det.pockets, &det.verts);
    let table = crate::output::format_db_table(&det.pockets).into_bytes();
    if defer_files {
        DbResult {
            table,
            deferred: Some((det, env)),
        }
    } else {
        crate::output::write_db_files(path, &det.pdb, &det.pockets, &det.verts, &env, threads);
        DbResult {
            table,
            deferred: None,
        }
    }
}

/// fpocket `process_pdb` for `-d` (database stdout) mode, returning formatted bytes
/// so batch `-F list -d` runs can parallelize across files while preserving exact input order.
pub fn process_db_to_vec(path: &str, p: &Params, threads: usize, mc: &dyn McBackend) -> Vec<u8> {
    process_db(path, p, threads, mc, false).table
}

/// fpocket `process_pdb`.
pub fn process(path: &str, p: &Params, threads: usize, mc: &dyn McBackend) {
    if path.is_empty() || path.len() >= 300 {
        eprintln!("! Invalid length for the pdb file name. (Max: 300, Min 1)");
        return;
    }
    let data = match std::fs::read(path) {
        Ok(d) => d,
        Err(_) => {
            eprintln!("! File {} does not exist", path);
            eprintln!("! PDB reading failed!");
            return;
        }
    };
    let det = match detect(path, &data, p, threads, mc) {
        Some(d) => d,
        None => {
            eprintln!("! PDB reading failed!");
            return;
        }
    };
    if p.db_run {
        let env: Vec<Vec<u32>> = surrounding_atoms_batch(&det.pdb, &det.pockets, &det.verts);
        let stdout = std::io::stdout();
        let mut lock = stdout.lock();
        crate::output::write_db_mt(path, &det.pdb, &det.pockets, &det.verts, &env, &mut lock, threads);
    } else {
        let t = std::time::Instant::now();
        crate::output::write_outputs(
            path,
            write_mode_for(p, path),
            &det.pdb,
            &det.pockets,
            &det.verts,
            threads,
        );
        if std::env::var_os("FPOCKET_FAST_PROFILE").is_some() {
            eprintln!(
                "[profile] {:<14} {:8.2} ms",
                "write",
                t.elapsed().as_secs_f64() * 1e3
            );
        }
    }
}

/// Collect inputs: -F list file, a directory given to -f, or a single file.
pub fn inputs(p: &Params) -> Vec<String> {
    if let Some(list) = &p.pdb_list {
        let txt = std::fs::read_to_string(list).unwrap_or_else(|_| {
            eprintln!("! The file {} could not be opened!", list);
            String::new()
        });
        return txt
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();
    }
    let path = std::path::Path::new(&p.pdb_path);
    if !p.pdb_path.is_empty() && path.is_dir() {
        let mut v: Vec<String> = std::fs::read_dir(path)
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .map(|e| e.path())
                    .filter(|q| q.is_file())
                    .filter(|q| {
                        matches!(
                            q.extension().and_then(|x| x.to_str()),
                            Some("pdb") | Some("cif") | Some("ent")
                        )
                    })
                    .map(|q| q.to_string_lossy().into_owned())
                    .collect()
            })
            .unwrap_or_default();
        v.sort();
        return v;
    }
    vec![p.pdb_path.clone()]
}

pub fn effective_threads(p: &Params) -> usize {
    if p.threads > 0 {
        return p.threads;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

pub fn wants_gpu(p: &Params) -> bool {
    p.device != Device::Cpu
}
