//! Pocket volumes: fpocket's Monte Carlo union-of-spheres estimate (same
//! bounding box, sample count and float arithmetic, but a deterministic
//! counter-based RNG so CPU and GPU agree bit-for-bit) and the convex hull
//! volume of the alpha sphere centres.

use crate::alpha::Vert;
use crate::delaunay::tetrahedralize;

pub const MC_REPS: usize = 100;
pub const CORRECT: f32 = -1.6;

#[inline(always)]
pub fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

#[inline(always)]
pub fn sample_unit(seed: u64, s: u64) -> (f32, f32, f32) {
    let h1 = mix64(seed.wrapping_add(s.wrapping_mul(2)));
    let h2 = mix64(seed.wrapping_add(s.wrapping_mul(2)).wrapping_add(1));
    const K: f32 = 1.0 / 16777216.0;
    (
        ((h1 >> 40) as f32) * K,
        (((h1 >> 16) & 0xff_ffff) as f32) * K,
        ((h2 >> 40) as f32) * K,
    )
}

/// One Monte Carlo job (one pocket).
#[derive(Clone, Debug)]
pub struct McJob {
    /// x, y, z, (r+correct)^2 per sphere
    pub spheres: Vec<[f32; 4]>,
    pub bmin: [f32; 3],
    pub bmax: [f32; 3],
    pub vbox: f32,
    pub seed: u64,
    pub niter: u32,
}

pub fn make_job(verts: &[&Vert], niter: i32, seed: u64) -> McJob {
    let correct = CORRECT;
    let (mut xmin, mut xmax, mut ymin, mut ymax, mut zmin, mut zmax) =
        (0f32, 0f32, 0f32, 0f32, 0f32, 0f32);
    for (i, v) in verts.iter().enumerate() {
        if i == 0 {
            xmin = v.x - v.ray + correct;
            xmax = v.x + v.ray + correct;
            ymin = v.y - v.ray + correct;
            ymax = v.y + v.ray + correct;
            zmin = v.z - v.ray + correct;
            zmax = v.z + v.ray + correct;
        } else {
            let t = v.x - v.ray + correct;
            if xmin > t {
                xmin = t;
            } else {
                let t2 = v.x + v.ray + correct;
                if xmax < t2 {
                    xmax = t2;
                }
            }
            let t = v.y - v.ray + correct;
            if ymin > t {
                ymin = t;
            } else {
                let t2 = v.y + v.ray + correct;
                if ymax < t2 {
                    ymax = t2;
                }
            }
            let t = v.z - v.ray + correct;
            if zmin > t {
                zmin = t;
            } else {
                let t2 = v.z + v.ray + correct;
                if zmax < t2 {
                    zmax = t2;
                }
            }
        }
    }
    let vbox = (xmax - xmin) * (ymax - ymin) * (zmax - zmin);
    let spheres = verts
        .iter()
        .map(|v| [v.x, v.y, v.z, (correct + v.ray) * (v.ray + correct)])
        .collect();
    McJob {
        spheres,
        bmin: [xmin, ymin, zmin],
        bmax: [xmax, ymax, zmax],
        vbox,
        seed,
        niter: niter.max(0) as u32,
    }
}

/// Final fpocket accumulation of the per-repetition hit counts.
pub fn finish_volume(job: &McJob, counts: &[u32]) -> f32 {
    let mut sum = 0f32;
    for &c in counts.iter() {
        sum += (c as f32) / (job.niter as f32) * job.vbox;
    }
    sum / (MC_REPS as f32)
}

#[inline(always)]
pub fn sample_point(job: &McJob, s: u64) -> (f32, f32, f32) {
    let (ux, uy, uz) = sample_unit(job.seed, s);
    let xr = job.bmin[0] + ux * (job.bmax[0] - job.bmin[0]);
    let yr = job.bmin[1] + uy * (job.bmax[1] - job.bmin[1]);
    let zr = job.bmin[2] + uz * (job.bmax[2] - job.bmin[2]);
    (xr, yr, zr)
}

#[inline(always)]
pub fn inside(sp: &[f32; 4], xr: f32, yr: f32, zr: f32) -> bool {
    let xt = sp[0] - xr;
    let yt = sp[1] - yr;
    let zt = sp[2] - zr;
    sp[3] > (xt * xt + yt * yt + zt * zt)
}

/// Brute-force reference evaluation (test oracle for the SIMD/GPU kernels).
pub fn run_job_reference(job: &McJob) -> Vec<u32> {
    let total = job.niter as usize * MC_REPS;
    let mut counts = vec![0u32; MC_REPS];
    for s in 0..total {
        let (x, y, z) = sample_point(job, s as u64);
        if job.spheres.iter().any(|sp| inside(sp, x, y, z)) {
            counts[s / job.niter as usize] += 1;
        }
    }
    counts
}

/// C ABI job descriptor (layout shared with csrc/fpf_mc.h and the CUDA code).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FpfMcJob {
    pub bmin: [f32; 3],
    pub bmax: [f32; 3],
    pub lo: [f64; 3],
    pub cs: [f64; 3],
    pub dims: [i32; 3],
    pub niter: u32,
    pub seed: u64,
    pub cell_off: u32,
    pub sph_off: u32,
    pub pad: [u32; 2],
}

/// All jobs of a structure (or a whole batch) flattened into the cell-binned
/// structure-of-arrays layout consumed by the C and CUDA kernels.
#[derive(Default)]
pub struct McBatch {
    pub jobs: Vec<FpfMcJob>,
    pub cell_start: Vec<u32>,
    pub sx: Vec<f32>,
    pub sy: Vec<f32>,
    pub sz: Vec<f32>,
    pub sr2: Vec<f32>,
}

impl McBatch {
    pub fn push(&mut self, job: &McJob) {
        let ext = [
            (job.bmax[0] - job.bmin[0]).max(1e-3) as f64,
            (job.bmax[1] - job.bmin[1]).max(1e-3) as f64,
            (job.bmax[2] - job.bmin[2]).max(1e-3) as f64,
        ];
        let cell = 1.5f64;
        let dims = [
            ((ext[0] / cell).ceil() as usize).clamp(1, 64),
            ((ext[1] / cell).ceil() as usize).clamp(1, 64),
            ((ext[2] / cell).ceil() as usize).clamp(1, 64),
        ];
        let cs = [
            ext[0] / dims[0] as f64,
            ext[1] / dims[1] as f64,
            ext[2] / dims[2] as f64,
        ];
        let lo = [job.bmin[0] as f64, job.bmin[1] as f64, job.bmin[2] as f64];
        let ncell = dims[0] * dims[1] * dims[2];
        let mut counts = vec![0u32; ncell + 1];
        let mut ranges: Vec<([usize; 3], [usize; 3], u32)> = Vec::with_capacity(job.spheres.len());
        let inv = [1.0 / cs[0], 1.0 / cs[1], 1.0 / cs[2]];
        let d0 = dims[0];
        let d1 = dims[1];
        let d2 = dims[2];
        for (k, sp) in job.spheres.iter().enumerate() {
            if sp[3] <= 0.0 {
                continue;
            }
            let r = (sp[3] as f64).max(0.0).sqrt() * 1.0001 + 1e-4;
            let c = [sp[0] as f64, sp[1] as f64, sp[2] as f64];
            let mut a = [0usize; 3];
            let mut b = [0usize; 3];
            let mut skip = false;
            for d in 0..3 {
                let l = ((c[d] - r - lo[d]) * inv[d]).floor();
                let h = ((c[d] + r - lo[d]) * inv[d]).floor();
                if h < 0.0 || l > (dims[d] - 1) as f64 {
                    skip = true;
                    break;
                }
                a[d] = l.max(0.0) as usize;
                b[d] = (h as usize).min(dims[d] - 1);
            }
            if skip {
                continue;
            }
            let _ = d2;
            for z in a[2]..=b[2] {
                let rz = z * d1;
                for y in a[1]..=b[1] {
                    let row = (rz + y) * d0;
                    for x in a[0]..=b[0] {
                        counts[row + x + 1] += 1;
                    }
                }
            }
            ranges.push((a, b, k as u32));
        }
        for i in 0..ncell {
            counts[i + 1] += counts[i];
        }
        let total = counts[ncell] as usize;
        let cell_off = self.cell_start.len() as u32;
        let sph_off = self.sx.len() as u32;
        self.cell_start.extend_from_slice(&counts);
        self.sx.resize(sph_off as usize + total, 0.0);
        self.sy.resize(sph_off as usize + total, 0.0);
        self.sz.resize(sph_off as usize + total, 0.0);
        self.sr2.resize(sph_off as usize + total, 0.0);
        let mut cursor = counts;
        for (a, b, k) in ranges {
            let sp = job.spheres[k as usize];
            for z in a[2]..=b[2] {
                let rz = z * d1;
                for y in a[1]..=b[1] {
                    let row = (rz + y) * d0;
                    for x in a[0]..=b[0] {
                        let ci = row + x;
                        let dst = sph_off as usize + cursor[ci] as usize;
                        cursor[ci] += 1;
                        self.sx[dst] = sp[0];
                        self.sy[dst] = sp[1];
                        self.sz[dst] = sp[2];
                        self.sr2[dst] = sp[3];
                    }
                }
            }
        }
        self.jobs.push(FpfMcJob {
            bmin: job.bmin,
            bmax: job.bmax,
            lo,
            cs,
            dims: [dims[0] as i32, dims[1] as i32, dims[2] as i32],
            niter: job.niter,
            seed: job.seed,
            cell_off,
            sph_off,
            pad: [0; 2],
        });
    }
}

extern "C" {
    fn fpf_mc_job_cpu(
        job: *const FpfMcJob,
        cell_start: *const u32,
        sx: *const f32,
        sy: *const f32,
        sz: *const f32,
        sr2: *const f32,
        counts: *mut u32,
    );
    fn fpf_cpu_path() -> *const std::os::raw::c_char;
    fn fpf_cpu_force(level: i32) -> i32;
}

/// Hit counts of job `j` of a batch on the CPU (SIMD path chosen by CPUID).
pub fn run_batch_job_cpu(b: &McBatch, j: usize) -> Vec<u32> {
    let mut counts = vec![0u32; MC_REPS];
    let job = &b.jobs[j];
    if job.niter == 0 {
        return counts;
    }
    unsafe {
        fpf_mc_job_cpu(
            job,
            b.cell_start.as_ptr(),
            b.sx.as_ptr(),
            b.sy.as_ptr(),
            b.sz.as_ptr(),
            b.sr2.as_ptr(),
            counts.as_mut_ptr(),
        );
    }
    counts
}

pub fn cpu_path() -> &'static str {
    unsafe {
        std::ffi::CStr::from_ptr(fpf_cpu_path())
            .to_str()
            .unwrap_or("?")
    }
}

/// Restrict the SIMD level (1 scalar, 2 avx2, 3 avx512, 0 best available).
pub fn cpu_force(level: i32) -> i32 {
    unsafe { fpf_cpu_force(level) }
}

/// qconvex "FS" volume of the alpha sphere centres written with "%.6f",
/// printed back with "%6.8g" and parsed as float (fpocket
/// `get_convex_hull_volume`).
pub fn convex_hull_volume(verts: &[&Vert]) -> f32 {
    if verts.len() < 10 {
        return 0.0;
    }
    let pts: Vec<[i64; 3]> = verts
        .iter()
        .map(|v| {
            [
                (v.x as f64 * 1e6).round_ties_even() as i64,
                (v.y as f64 * 1e6).round_ties_even() as i64,
                (v.z as f64 * 1e6).round_ties_even() as i64,
            ]
        })
        .collect();
    let tri = tetrahedralize(&pts);
    if tri.tets.is_empty() {
        return -1.0;
    }
    let mut vol = 0f64;
    for t in &tri.tets {
        let a = pts[t[0] as usize];
        let b = pts[t[1] as usize];
        let c = pts[t[2] as usize];
        let d = pts[t[3] as usize];
        let u = [
            (a[0] - d[0]) as i128,
            (a[1] - d[1]) as i128,
            (a[2] - d[2]) as i128,
        ];
        let v = [
            (b[0] - d[0]) as i128,
            (b[1] - d[1]) as i128,
            (b[2] - d[2]) as i128,
        ];
        let w = [
            (c[0] - d[0]) as i128,
            (c[1] - d[1]) as i128,
            (c[2] - d[2]) as i128,
        ];
        let det = u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
            + u[2] * (v[0] * w[1] - v[1] * w[0]);
        vol += det.unsigned_abs() as f64;
    }
    let vol = vol / 6.0 * 1e-18;
    crate::cfmt::via_sig_digits_f32(vol, 8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alpha::Vert;

    fn random_job(seed: u64, n: usize) -> McJob {
        let mut vs = Vec::new();
        for i in 0..n as u64 {
            let h = mix64(seed ^ (i * 7919));
            let f = |k: u32| ((h >> (k * 16)) & 0xffff) as f32 / 65535.0;
            vs.push(Vert {
                x: 10.0 * f(0),
                y: 10.0 * f(1),
                z: 10.0 * f(2),
                ray: 3.4 + 2.8 * f(3),
                ..Default::default()
            });
        }
        let r: Vec<&Vert> = vs.iter().collect();
        make_job(&r, 300, seed)
    }

    #[test]
    fn simd_paths_match_reference() {
        let best = cpu_force(0);
        for n in [1usize, 5, 17, 60, 250] {
            let job = random_job(n as u64 * 31 + 1, n);
            let reference = run_job_reference(&job);
            let mut b = McBatch::default();
            b.push(&random_job(999, 7)); // non-zero offsets for the job under test
            b.push(&job);
            for level in 1..=best {
                cpu_force(level);
                assert_eq!(
                    run_batch_job_cpu(&b, 1),
                    reference,
                    "n={} level={}",
                    n,
                    level
                );
            }
        }
        cpu_force(0);
    }
}
