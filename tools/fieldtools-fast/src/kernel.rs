use crate::cuda::FieldGpu;
use crate::simd::{self, RunSums, SimdBackend, TargetGeom};
use crate::topology::{QmChargesData, Target, Topology};
use crate::trajectory::{Frame, Trajectory, TrajectoryStream};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Exact physical constants matching FieldTools.py:
/// 1 Bohr = 0.529177249 Angstrom
/// 1 a.u. electric field = 5.14 * 1000 MV/cm
/// 1 a.u. energy = 2625.5 kJ/mol
const BOHR_TO_ANG: f64 = 0.529177249;
const AU_TO_MV_CM: f64 = 5140.0;
const AU_TO_KJ_MOL: f64 = 2625.5;
const K_FIELD: f64 = AU_TO_MV_CM * BOHR_TO_ANG * BOHR_TO_ANG;
const K_ENERGY: f64 = AU_TO_KJ_MOL * BOHR_TO_ANG;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    Fp64,
    Fp32,
}

#[derive(Debug, Clone)]
pub struct ComponentSchema {
    /// Ordered component names: ["Total", "Protein", "Solvent", <solvent...>, <resname_resid...>]
    pub names: Vec<String>,
    /// For each component index >= 3, whether it is a solvent component.
    pub is_solvent_comp: Vec<bool>,
    /// Per-atom component index into `names` (always >= 3).
    pub atom_comp: Vec<usize>,
}

/// Contiguous non-excluded slice of atoms belonging to the same component.
#[derive(Debug, Clone, Copy)]
pub struct AtomRun {
    pub comp_idx: usize,
    pub start: usize,
    pub end: usize,
}

pub struct FieldResults {
    pub target_names: Vec<String>,
    pub component_names: Vec<String>,
    /// fields[target_idx][comp_idx][frame_idx]
    pub fields: Vec<Vec<Vec<f64>>>,
    /// energies[target_idx][comp_idx][frame_idx] (Some if energy_out requested)
    pub energies: Option<Vec<Vec<Vec<f64>>>>,
}

pub fn build_component_schema(topo: &Topology, solvent_list: &[String]) -> ComponentSchema {
    let mut names: Vec<String> = Vec::new();
    let mut name_to_idx: HashMap<String, usize> = HashMap::new();
    let mut is_solvent_comp: Vec<bool> = Vec::new();

    for &fixed in &["Total", "Protein", "Solvent"] {
        let idx = names.len();
        names.push(fixed.to_string());
        name_to_idx.insert(fixed.to_string(), idx);
        is_solvent_comp.push(false);
    }

    let mut solvent_set: HashMap<&str, usize> = HashMap::new();
    for s in solvent_list {
        let idx = *name_to_idx.entry(s.clone()).or_insert_with(|| {
            let i = names.len();
            names.push(s.clone());
            is_solvent_comp.push(true);
            i
        });
        solvent_set.insert(s.as_str(), idx);
    }

    let n_atoms = topo.n_atoms();
    let mut atom_comp = Vec::with_capacity(n_atoms);
    let mut last_res: Option<(&str, &str, usize)> = None;
    for a in 0..n_atoms {
        let rname = topo.res_names[a].as_str();
        if let Some(&sidx) = solvent_set.get(rname) {
            atom_comp.push(sidx);
            last_res = None;
        } else {
            let rid = topo.res_ids[a].as_str();
            if let Some((lr, lid, lidx)) = last_res {
                if lr == rname && lid == rid {
                    atom_comp.push(lidx);
                    continue;
                }
            }
            let key = format!("{}_{}", rname, rid);
            let idx = *name_to_idx.entry(key.clone()).or_insert_with(|| {
                let i = names.len();
                names.push(key);
                is_solvent_comp.push(false);
                i
            });
            last_res = Some((rname, rid, idx));
            atom_comp.push(idx);
        }
    }

    ComponentSchema {
        names,
        is_solvent_comp,
        atom_comp,
    }
}

/// Pre-build branchless contiguous runs of included atoms per component for a target.
fn build_target_runs(schema: &ComponentSchema, excluded: &[bool]) -> Vec<AtomRun> {
    let n = excluded.len();
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        if excluded[i] {
            i += 1;
            continue;
        }
        let comp = schema.atom_comp[i];
        let start = i;
        i += 1;
        while i < n && !excluded[i] && schema.atom_comp[i] == comp {
            i += 1;
        }
        runs.push(AtomRun {
            comp_idx: comp,
            start,
            end: i,
        });
    }
    runs
}

/// Geometry of target `target` in `frame`, computed exactly as FieldTools does (vector targets:
/// bond midpoint and unit bond vector).
pub fn target_geom(frame: &Frame, target: &Target) -> TargetGeom {
    if target.atoms.len() == 2 {
        let (a0, a1) = (target.atoms[0], target.atoms[1]);
        let x0 = frame.xs[a0] as f64;
        let y0 = frame.ys[a0] as f64;
        let z0 = frame.zs[a0] as f64;
        let x1 = frame.xs[a1] as f64;
        let y1 = frame.ys[a1] as f64;
        let z1 = frame.zs[a1] as f64;
        let dvx = x1 - x0;
        let dvy = y1 - y0;
        let dvz = z1 - z0;
        let norm = (dvx * dvx + dvy * dvy + dvz * dvz).sqrt();
        TargetGeom {
            tx: 0.5 * (x0 + x1),
            ty: 0.5 * (y0 + y1),
            tz: 0.5 * (z0 + z1),
            vx: dvx / norm,
            vy: dvy / norm,
            vz: dvz / norm,
        }
    } else {
        let a0 = target.atoms[0];
        TargetGeom {
            tx: frame.xs[a0] as f64,
            ty: frame.ys[a0] as f64,
            tz: frame.zs[a0] as f64,
            vx: 0.0,
            vy: 0.0,
            vz: 0.0,
        }
    }
}

/// Accumulate raw run sums directly into per-component buffers for one (frame, target),
/// preserving the exact run summation order and folding Protein / Solvent / Total.
#[allow(clippy::too_many_arguments)]
fn eval_target_cpu_into(
    frame: &Frame,
    charges_f64: &[f64],
    charges_f32: &[f32],
    target: &Target,
    runs: &[AtomRun],
    schema: &ComponentSchema,
    calc_energy: bool,
    precision: Precision,
    backend: SimdBackend,
    comp_f: &mut [f64],
    comp_e: Option<&mut [f64]>,
) {
    let n_comp = schema.names.len();
    comp_f.fill(0.0);
    let mut comp_e = comp_e;
    if let Some(ref mut ce) = comp_e {
        ce.fill(0.0);
    }
    let g = target_geom(frame, target);
    let is_vector = target.atoms.len() == 2;
    let target_q = charges_f64[target.atoms[0]];
    for run in runs {
        let (lo, hi) = (run.start, run.end);
        let (xs, ys, zs) = (&frame.xs[lo..hi], &frame.ys[lo..hi], &frame.zs[lo..hi]);
        let (sum_f, sum_e) = match (precision, is_vector) {
            (Precision::Fp64, true) => simd::vector_fp64(backend, xs, ys, zs, &charges_f64[lo..hi], &g),
            (Precision::Fp64, false) => simd::point_fp64(backend, xs, ys, zs, &charges_f64[lo..hi], &g, calc_energy),
            (Precision::Fp32, true) => simd::vector_fp32(backend, xs, ys, zs, &charges_f32[lo..hi], &g),
            (Precision::Fp32, false) => simd::point_fp32(backend, xs, ys, zs, &charges_f32[lo..hi], &g, calc_energy),
        };
        comp_f[run.comp_idx] += -K_FIELD * sum_f;
        if !is_vector {
            if let Some(ref mut ce) = comp_e {
                ce[run.comp_idx] += K_ENERGY * target_q * sum_e;
            }
        }
    }
    let fold = |v: &mut [f64]| {
        let mut protein = 0.0f64;
        let mut solvent = 0.0f64;
        for (c, &val) in v.iter().enumerate().take(n_comp).skip(3) {
            if schema.is_solvent_comp[c] {
                solvent += val;
            } else {
                protein += val;
            }
        }
        v[0] = protein + solvent;
        v[1] = protein;
        v[2] = solvent;
    };
    fold(comp_f);
    if let Some(ref mut ce) = comp_e {
        fold(ce);
    }
}

/// Streaming CPU-only entry point: reads and decodes each frame once on a worker thread into
/// reusable L2-hot scratch buffers, evaluates all targets for that frame, and stores compact
/// per-worker results with zero per-frame heap allocations.
#[allow(clippy::too_many_arguments)]
pub fn compute_fields_stream(
    topo: &Topology,
    stream: &TrajectoryStream,
    targets: &[Target],
    solvent_list: &[String],
    qm_charges: Option<&QmChargesData>,
    calc_energy: bool,
    precision: Precision,
    threads: usize,
) -> Result<FieldResults, String> {
    let schema = build_component_schema(topo, solvent_list);
    let target_runs: Vec<Vec<AtomRun>> = targets
        .iter()
        .map(|t| build_target_runs(&schema, &t.excluded_atoms))
        .collect();

    let n_frames = stream.n_frames();
    let n_targets = targets.len();
    let n_comp = schema.names.len();

    let base_charges_f64 = &topo.charges;
    let base_charges_f32: Vec<f32> = base_charges_f64.iter().map(|&q| q as f32).collect();

    let frame_charges_opt: Option<Vec<(Vec<f64>, Vec<f32>)>> = qm_charges.map(|qm| {
        let mut cur_f64 = base_charges_f64.clone();
        let mut out = Vec::with_capacity(n_frames);
        for f in 0..n_frames {
            if let Some(updates) = qm.frame_updates.get(f) {
                for &(idx, q) in updates {
                    cur_f64[idx] = q;
                }
            }
            let cur_f32: Vec<f32> = cur_f64.iter().map(|&q| q as f32).collect();
            out.push((cur_f64.clone(), cur_f32));
        }
        out
    });
    let charges_of = |f: usize| -> (&[f64], &[f32]) {
        match &frame_charges_opt {
            Some(fc) => (fc[f].0.as_slice(), fc[f].1.as_slice()),
            None => (base_charges_f64.as_slice(), base_charges_f32.as_slice()),
        }
    };

    let simd = SimdBackend::detect();
    let workers = threads.max(1).min(n_frames.max(1));
    let batch = (n_frames / (workers * 4)).clamp(1, 8);
    let next_frame = AtomicUsize::new(0);
    let stride_f = n_targets * n_comp;
    let est_per_worker = n_frames.div_ceil(workers);

    struct WorkerBuf {
        frame_ids: Vec<usize>,
        fields: Vec<f64>,
        energies: Vec<f64>,
        err: Option<String>,
    }

    let mut worker_bufs: Vec<WorkerBuf> = (0..workers)
        .map(|_| WorkerBuf {
            frame_ids: Vec::with_capacity(est_per_worker),
            fields: Vec::with_capacity(est_per_worker * stride_f),
            energies: if calc_energy {
                Vec::with_capacity(est_per_worker * stride_f)
            } else {
                Vec::new()
            },
            err: None,
        })
        .collect();

    let work = |wb: &mut WorkerBuf| {
        let mut raw_buf = Vec::new();
        let mut frame = Frame {
            xs: Vec::new(),
            ys: Vec::new(),
            zs: Vec::new(),
        };
        let mut comp_f = vec![0.0f64; n_comp];
        let mut comp_e = if calc_energy {
            vec![0.0f64; n_comp]
        } else {
            Vec::new()
        };
        loop {
            let f0 = next_frame.fetch_add(batch, Ordering::Relaxed);
            if f0 >= n_frames {
                break;
            }
            let f1 = (f0 + batch).min(n_frames);
            for f in f0..f1 {
                if let Err(e) = stream.read_frame_into(f, &mut raw_buf, &mut frame) {
                    wb.err = Some(e);
                    return;
                }
                let (qf64, qf32) = charges_of(f);
                wb.frame_ids.push(f);
                let f_base = wb.fields.len();
                wb.fields.resize(f_base + stride_f, 0.0);
                if calc_energy {
                    wb.energies.resize(f_base + stride_f, 0.0);
                }
                for t in 0..n_targets {
                    let off = f_base + t * n_comp;
                    let ce_opt = if calc_energy {
                        Some(comp_e.as_mut_slice())
                    } else {
                        None
                    };
                    eval_target_cpu_into(
                        &frame,
                        qf64,
                        qf32,
                        &targets[t],
                        &target_runs[t],
                        &schema,
                        calc_energy,
                        precision,
                        simd,
                        &mut comp_f,
                        ce_opt,
                    );
                    wb.fields[off..off + n_comp].copy_from_slice(&comp_f);
                    if calc_energy {
                        wb.energies[off..off + n_comp].copy_from_slice(&comp_e);
                    }
                }
            }
        }
    };

    if workers <= 1 {
        work(&mut worker_bufs[0]);
    } else {
        std::thread::scope(|s| {
            for wb in worker_bufs.iter_mut() {
                let work = &work;
                s.spawn(move || work(wb));
            }
        });
    }

    for wb in &worker_bufs {
        if let Some(ref e) = wb.err {
            return Err(e.clone());
        }
    }

    let mut fields = vec![vec![vec![0.0f64; n_frames]; n_comp]; n_targets];
    let mut energies = if calc_energy {
        Some(vec![vec![vec![0.0f64; n_frames]; n_comp]; n_targets])
    } else {
        None
    };

    for wb in &worker_bufs {
        for (idx, &f) in wb.frame_ids.iter().enumerate() {
            let f_base = idx * stride_f;
            for t in 0..n_targets {
                let off = f_base + t * n_comp;
                let fs = &wb.fields[off..off + n_comp];
                for c in 0..n_comp {
                    fields[t][c][f] = fs[c];
                }
                if let Some(ref mut en) = energies {
                    let es = &wb.energies[off..off + n_comp];
                    for c in 0..n_comp {
                        en[t][c][f] = es[c];
                    }
                }
            }
        }
    }

    Ok(FieldResults {
        target_names: targets.iter().map(|t| t.name.clone()).collect(),
        component_names: schema.names,
        fields,
        energies,
    })
}

/// Raw per-run sums of one (frame, target) on the CPU.
#[allow(clippy::too_many_arguments)]
fn run_sums_cpu(
    frame: &Frame,
    charges_f64: &[f64],
    charges_f32: &[f32],
    target: &Target,
    runs: &[AtomRun],
    calc_energy: bool,
    precision: Precision,
    backend: SimdBackend,
    out: &mut Vec<RunSums>,
) {
    out.clear();
    let g = target_geom(frame, target);
    let is_vector = target.atoms.len() == 2;
    for run in runs {
        let (lo, hi) = (run.start, run.end);
        let (xs, ys, zs) = (&frame.xs[lo..hi], &frame.ys[lo..hi], &frame.zs[lo..hi]);
        out.push(match (precision, is_vector) {
            (Precision::Fp64, true) => simd::vector_fp64(backend, xs, ys, zs, &charges_f64[lo..hi], &g),
            (Precision::Fp64, false) => simd::point_fp64(backend, xs, ys, zs, &charges_f64[lo..hi], &g, calc_energy),
            (Precision::Fp32, true) => simd::vector_fp32(backend, xs, ys, zs, &charges_f32[lo..hi], &g),
            (Precision::Fp32, false) => simd::point_fp32(backend, xs, ys, zs, &charges_f32[lo..hi], &g, calc_energy),
        });
    }
}

/// Turn raw run sums into per-component fields (and energies) for one (frame, target), with the
/// Protein / Solvent / Total aggregates. Shared by the CPU and CUDA backends.
fn aggregate_components(
    sums: &[RunSums],
    runs: &[AtomRun],
    schema: &ComponentSchema,
    is_vector: bool,
    calc_energy: bool,
    target_q: f64,
) -> (Vec<f64>, Option<Vec<f64>>) {
    let n_comp = schema.names.len();
    let mut comp_f = vec![0.0f64; n_comp];
    let mut comp_e = if calc_energy { Some(vec![0.0f64; n_comp]) } else { None };
    for (run, &(sum_f, sum_e)) in runs.iter().zip(sums) {
        comp_f[run.comp_idx] += -K_FIELD * sum_f;
        if !is_vector {
            if let Some(ref mut ce) = comp_e {
                ce[run.comp_idx] += K_ENERGY * target_q * sum_e;
            }
        }
    }

    let fold = |v: &mut Vec<f64>| {
        let mut protein = 0.0f64;
        let mut solvent = 0.0f64;
        for (c, &val) in v.iter().enumerate().take(n_comp).skip(3) {
            if schema.is_solvent_comp[c] {
                solvent += val;
            } else {
                protein += val;
            }
        }
        v[0] = protein + solvent;
        v[1] = protein;
        v[2] = solvent;
    };
    fold(&mut comp_f);
    if let Some(ref mut ce) = comp_e {
        fold(ce);
    }
    (comp_f, comp_e)
}

/// Compute device for [`compute_fields`].
pub enum Backend<'a> {
    Cpu { threads: usize },
    Cuda(&'a FieldGpu),
}

#[allow(clippy::too_many_arguments)]
pub fn compute_fields(
    topo: &Topology,
    traj: &Trajectory,
    targets: &[Target],
    solvent_list: &[String],
    qm_charges: Option<&QmChargesData>,
    calc_energy: bool,
    precision: Precision,
    backend: Backend,
) -> Result<FieldResults, String> {
    let schema = build_component_schema(topo, solvent_list);
    let target_runs: Vec<Vec<AtomRun>> = targets
        .iter()
        .map(|t| build_target_runs(&schema, &t.excluded_atoms))
        .collect();

    let n_frames = traj.frames.len();
    let n_targets = targets.len();
    let n_comp = schema.names.len();
    let n_tasks = n_frames * n_targets;

    // Precompute per-frame charges only if QM charges are provided; otherwise share base charges.
    let base_charges_f64 = &topo.charges;
    let base_charges_f32: Vec<f32> = base_charges_f64.iter().map(|&q| q as f32).collect();

    let frame_charges_opt: Option<Vec<(Vec<f64>, Vec<f32>)>> = qm_charges.map(|qm| {
        let mut cur_f64 = base_charges_f64.clone();
        let mut out = Vec::with_capacity(n_frames);
        for f in 0..n_frames {
            if let Some(updates) = qm.frame_updates.get(f) {
                for &(idx, q) in updates {
                    cur_f64[idx] = q;
                }
            }
            let cur_f32: Vec<f32> = cur_f64.iter().map(|&q| q as f32).collect();
            out.push((cur_f64.clone(), cur_f32));
        }
        out
    });
    let charges_of = |f: usize| -> (&[f64], &[f32]) {
        match &frame_charges_opt {
            Some(fc) => (fc[f].0.as_slice(), fc[f].1.as_slice()),
            None => (base_charges_f64.as_slice(), base_charges_f32.as_slice()),
        }
    };
    let finish_task = |task_idx: usize, sums: &[RunSums]| {
        let f = task_idx / n_targets;
        let t = task_idx % n_targets;
        let target_q = charges_of(f).0[targets[t].atoms[0]];
        aggregate_components(sums, &target_runs[t], &schema, targets[t].atoms.len() == 2, calc_energy, target_q)
    };

    // Output slots: task_idx = frame_idx * n_targets + target_idx
    type CompPair = (Vec<f64>, Option<Vec<f64>>);
    type WorkerItem = (usize, usize, Vec<f64>, Option<Vec<f64>>);
    let mut raw_results: Vec<Option<CompPair>> = vec![None; n_tasks];

    match backend {
        Backend::Cuda(gpu) => {
            let runs_flat: Vec<(usize, AtomRun)> = target_runs
                .iter()
                .enumerate()
                .flat_map(|(t, rs)| rs.iter().map(move |r| (t, *r)))
                .collect();
            let geoms: Vec<TargetGeom> = (0..n_tasks)
                .map(|i| target_geom(&traj.frames[i / n_targets], &targets[i % n_targets]))
                .collect();
            let frame_q: Vec<(&[f64], &[f32])> = (0..n_frames).map(charges_of).collect();
            let sums = gpu.run_sums(traj, &frame_q, targets, &runs_flat, &geoms, calc_energy, precision)?;
            let n_runs = runs_flat.len();
            let mut off = 0;
            let mut run_off = vec![0usize; n_targets];
            for t in 0..n_targets {
                run_off[t] = off;
                off += target_runs[t].len();
            }
            for (task_idx, slot) in raw_results.iter_mut().enumerate().take(n_tasks) {
                let f = task_idx / n_targets;
                let t = task_idx % n_targets;
                let base = f * n_runs + run_off[t];
                *slot = Some(finish_task(task_idx, &sums[base..base + target_runs[t].len()]));
            }
        }
        Backend::Cpu { threads } => {
            let simd = SimdBackend::detect();
            // Lock-free dynamic work-queue across frames using std::thread::scope.
            // Zero spin-barriers: threads exit when the queue is empty -> safe under taskset -c 0 -t 8.
            let workers = threads.max(1).min(n_frames.max(1));
            let next_frame = AtomicUsize::new(0);
            let work = |out: &mut Vec<WorkerItem>| {
                let mut sums = Vec::new();
                loop {
                    let f = next_frame.fetch_add(1, Ordering::Relaxed);
                    if f >= n_frames {
                        break;
                    }
                    let (qf64, qf32) = charges_of(f);
                    for t in 0..n_targets {
                        let task_idx = f * n_targets + t;
                        run_sums_cpu(&traj.frames[f], qf64, qf32, &targets[t], &target_runs[t], calc_energy, precision, simd, &mut sums);
                        let (cf, ce) = finish_task(task_idx, &sums);
                        out.push((f, t, cf, ce));
                    }
                }
            };
            let mut thread_outputs: Vec<Vec<WorkerItem>> = vec![Vec::new(); workers];
            if workers <= 1 {
                work(&mut thread_outputs[0]);
            } else {
                std::thread::scope(|s| {
                    for out_slot in thread_outputs.iter_mut() {
                        let work = &work;
                        s.spawn(move || work(out_slot));
                    }
                });
            }
            for chunk in thread_outputs {
                for (f, t, cf, ce) in chunk {
                    raw_results[f * n_targets + t] = Some((cf, ce));
                }
            }
        }
    }

    // Transpose into fields[target][comp][frame]
    let mut fields = vec![vec![vec![0.0f64; n_frames]; n_comp]; n_targets];
    let mut energies = if calc_energy {
        Some(vec![vec![vec![0.0f64; n_frames]; n_comp]; n_targets])
    } else {
        None
    };

    for f in 0..n_frames {
        for t in 0..n_targets {
            let task_idx = f * n_targets + t;
            let (cf, ce) = raw_results[task_idx].take().unwrap();
            for c in 0..n_comp {
                fields[t][c][f] = cf[c];
            }
            if let (Some(ref mut en), Some(ce_vec)) = (&mut energies, ce) {
                for c in 0..n_comp {
                    en[t][c][f] = ce_vec[c];
                }
            }
        }
    }

    Ok(FieldResults {
        target_names: targets.iter().map(|t| t.name.clone()).collect(),
        component_names: schema.names,
        fields,
        energies,
    })
}
