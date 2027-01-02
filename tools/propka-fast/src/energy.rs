use std::sync::atomic::{AtomicU8, Ordering};

use crate::group::{Atom, Conformation, Group};
use crate::math::{angle_distance_factors, squared_distance, Vec3};
use crate::params::Parameters;
use crate::spatial::{FlatGrid, SpatialGrid};

/// Runtime-dispatched CPU SIMD path for desolvation (`PROPKA_FAST_SIMD=scalar|avx2|avx512`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuSimd {
    Scalar,
    Avx2,
    Avx512,
}

static SIMD_LEVEL: AtomicU8 = AtomicU8::new(0); // 0=auto, 1=scalar, 2=avx2, 3=avx512

impl CpuSimd {
    #[inline]
    pub fn hw_best() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                return CpuSimd::Avx512;
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                return CpuSimd::Avx2;
            }
        }
        CpuSimd::Scalar
    }

    pub fn set_forced(level: Option<CpuSimd>) -> Self {
        let best = Self::hw_best();
        let rank = |s: CpuSimd| match s {
            CpuSimd::Scalar => 1u8,
            CpuSimd::Avx2 => 2u8,
            CpuSimd::Avx512 => 3u8,
        };
        let target = match level {
            Some(req) if rank(req) <= rank(best) => req,
            _ => best,
        };
        SIMD_LEVEL.store(rank(target), Ordering::Relaxed);
        target
    }

    #[inline]
    pub fn active() -> Self {
        match SIMD_LEVEL.load(Ordering::Relaxed) {
            1 => CpuSimd::Scalar,
            2 => CpuSimd::Avx2,
            3 => CpuSimd::Avx512,
            _ => Self::set_forced(None),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            CpuSimd::Scalar => "scalar",
            CpuSimd::Avx2 => "avx2",
            CpuSimd::Avx512 => "avx512",
        }
    }
}

const MIN_DISTANCE: f64 = 2.75;
const MIN_DISTANCE_4TH: f64 = MIN_DISTANCE * MIN_DISTANCE * MIN_DISTANCE * MIN_DISTANCE;
const DIELECTRIC1: f64 = 160.0;
const DIELECTRIC2: f64 = 30.0;
const PKA_SCALING1: f64 = 244.12;
const BACKBONE_DIST1: f64 = 6.0;
const BACKBONE_DIST2: f64 = 3.0;
const FANGLE_MIN: f64 = 0.001;
const PKA_SCALING2: f64 = 0.8;
const COMBINED_NUM_BURIED_MAX: f64 = 900.0;
const SEPARATE_NUM_BURIED_MAX: f64 = 400.0;

#[inline]
pub fn make_res_key(chain_id: u8, res_num: i32) -> u64 {
    ((chain_id as u64) << 32) | ((res_num as u32) as u64)
}

/// SoA heavy-atom cache for auto-vectorized radial volume desolvation.
pub struct HeavyAtomSoA {
    xs: Vec<f64>,
    ys: Vec<f64>,
    zs: Vec<f64>,
    vdw: Vec<f64>,
    res_keys: Vec<u64>,
    cell_spans: Vec<(Vec3, Vec3, usize, usize)>,
}

impl HeavyAtomSoA {
    pub fn build(atoms: &[Atom], params: &Parameters) -> Self {
        let mut raw: Vec<(f64, f64, f64, f64, u64)> = Vec::with_capacity(atoms.len());
        let v_c = params.vdw_volume.get("C").copied().unwrap_or(1.40);
        let v_c4 = params.vdw_volume.get("C4").copied().unwrap_or(2.64);
        let v_n = params.vdw_volume.get("N").copied().unwrap_or(1.06);
        let v_o = params.vdw_volume.get("O").copied().unwrap_or(1.00);
        let v_s = params.vdw_volume.get("S").copied().unwrap_or(1.66);

        for a in atoms {
            if a.element == "H" {
                continue;
            }
            let rkey = make_res_key(a.chain_id, a.res_num);
            let v = match a.element.as_str() {
                "C" => {
                    if a.name == "CA" || a.name == "C" {
                        v_c
                    } else {
                        v_c4
                    }
                }
                "N" => v_n,
                "O" => v_o,
                "S" => v_s,
                other => params.vdw_for(other, a.name.as_str()),
            };
            raw.push((a.pos.x, a.pos.y, a.pos.z, v, rkey));
        }

        let n = raw.len();
        if n <= 384 {
            let mut xs = Vec::with_capacity(n);
            let mut ys = Vec::with_capacity(n);
            let mut zs = Vec::with_capacity(n);
            let mut vdw = Vec::with_capacity(n);
            let mut res_keys = Vec::with_capacity(n);
            for (x, y, z, v, rk) in raw {
                xs.push(x);
                ys.push(y);
                zs.push(z);
                vdw.push(v);
                res_keys.push(rk);
            }
            return Self {
                xs,
                ys,
                zs,
                vdw,
                res_keys,
                cell_spans: Vec::new(),
            };
        }

        const CELL: f64 = 10.0;
        const INV_CELL: f64 = 1.0 / CELL;
        let mut lo = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut hi = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &(x, y, z, _, _) in &raw {
            if x < lo.x { lo.x = x; }
            if y < lo.y { lo.y = y; }
            if z < lo.z { lo.z = z; }
            if x > hi.x { hi.x = x; }
            if y > hi.y { hi.y = y; }
            if z > hi.z { hi.z = z; }
        }
        let min_cx = (lo.x * INV_CELL).floor();
        let min_cy = (lo.y * INV_CELL).floor();
        let min_cz = (lo.z * INV_CELL).floor();
        let max_cx = (hi.x * INV_CELL).floor();
        let max_cy = (hi.y * INV_CELL).floor();
        let max_cz = (hi.z * INV_CELL).floor();
        let dx_f = max_cx - min_cx + 1.0;
        let dy_f = max_cy - min_cy + 1.0;
        let dz_f = max_cz - min_cz + 1.0;
        if dx_f.is_finite()
            && dy_f.is_finite()
            && dz_f.is_finite()
            && dx_f * dy_f * dz_f <= ((n * 8).max(4096).min(262_144) as f64)
        {
            let dx = dx_f as usize;
            let dy = dy_f as usize;
            let dz = dz_f as usize;
            let ncell = dx * dy * dz;
            let d01 = dx * dy;
            let mcx = min_cx as i32;
            let mcy = min_cy as i32;
            let mcz = min_cz as i32;
            let mut counts = vec![0u32; ncell];
            let mut active: Vec<u32> = Vec::with_capacity(n / 8 + 16);
            let mut cell_of = Vec::with_capacity(n);
            for &(x, y, z, _, _) in &raw {
                let ix = ((x * INV_CELL).floor() as i32 - mcx).clamp(0, dx as i32 - 1) as usize;
                let iy = ((y * INV_CELL).floor() as i32 - mcy).clamp(0, dy as i32 - 1) as usize;
                let iz = ((z * INV_CELL).floor() as i32 - mcz).clamp(0, dz as i32 - 1) as usize;
                let c = iz * d01 + iy * dx + ix;
                if counts[c] == 0 {
                    active.push(c as u32);
                }
                counts[c] += 1;
                cell_of.push(c as u32);
            }
            let mut starts = vec![0u32; ncell];
            let mut cell_spans = Vec::with_capacity(active.len());
            let mut off = 0u32;
            for &c in &active {
                let cu = c as usize;
                let cnt = counts[cu];
                starts[cu] = off;
                cell_spans.push((
                    Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
                    Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
                    off as usize,
                    (off + cnt) as usize,
                ));
                off += cnt;
            }
            // Map cell id -> span index using counts array (reused!)
            for (si, &c) in active.iter().enumerate() {
                counts[c as usize] = si as u32;
            }
            let mut xs = vec![0.0; n];
            let mut ys = vec![0.0; n];
            let mut zs = vec![0.0; n];
            let mut vdw = vec![0.0; n];
            let mut res_keys = vec![0u64; n];
            for (i, &(x, y, z, v, rk)) in raw.iter().enumerate() {
                let cu = cell_of[i] as usize;
                let dst = starts[cu] as usize;
                starts[cu] = (dst + 1) as u32;
                xs[dst] = x;
                ys[dst] = y;
                zs[dst] = z;
                vdw[dst] = v;
                res_keys[dst] = rk;
                let sp = &mut cell_spans[counts[cu] as usize];
                if x < sp.0.x { sp.0.x = x; }
                if y < sp.0.y { sp.0.y = y; }
                if z < sp.0.z { sp.0.z = z; }
                if x > sp.1.x { sp.1.x = x; }
                if y > sp.1.y { sp.1.y = y; }
                if z > sp.1.z { sp.1.z = z; }
            }
            return Self {
                xs,
                ys,
                zs,
                vdw,
                res_keys,
                cell_spans,
            };
        }

        let mut keyed: Vec<((i32, i32, i32), usize)> = raw
            .iter()
            .enumerate()
            .map(|(i, &(x, y, z, _, _))| {
                (
                    (
                        (x * INV_CELL).floor() as i32,
                        (y * INV_CELL).floor() as i32,
                        (z * INV_CELL).floor() as i32,
                    ),
                    i,
                )
            })
            .collect();
        keyed.sort_unstable_by_key(|k| k.0);

        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        let mut zs = Vec::with_capacity(n);
        let mut vdw = Vec::with_capacity(n);
        let mut res_keys = Vec::with_capacity(n);
        let mut cell_spans = Vec::new();

        let mut idx = 0;
        while idx < n {
            let ck = keyed[idx].0;
            let start = xs.len();
            let mut min_p = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
            let mut max_p = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            while idx < n && keyed[idx].0 == ck {
                let (x, y, z, v, rk) = raw[keyed[idx].1];
                if x < min_p.x { min_p.x = x; }
                if y < min_p.y { min_p.y = y; }
                if z < min_p.z { min_p.z = z; }
                if x > max_p.x { max_p.x = x; }
                if y > max_p.y { max_p.y = y; }
                if z > max_p.z { max_p.z = z; }
                xs.push(x);
                ys.push(y);
                zs.push(z);
                vdw.push(v);
                res_keys.push(rk);
                idx += 1;
            }
            let end = xs.len();
            cell_spans.push((min_p, max_p, start, end));
        }

        Self {
            xs,
            ys,
            zs,
            vdw,
            res_keys,
            cell_spans,
        }
    }

}

struct DesolvQuery {
    gx: f64,
    gy: f64,
    gz: f64,
    group_rkey: u64,
    desolv_sq: f64,
    buried_sq: f64,
}

impl HeavyAtomSoA {
    #[inline]
    fn scan_range_scalar(
        &self,
        start: usize,
        end: usize,
        q: &DesolvQuery,
        volume: &mut f64,
        num_buried: &mut u32,
    ) {
        let xs = &self.xs[start..end];
        let ys = &self.ys[start..end];
        let zs = &self.zs[start..end];
        let vdw = &self.vdw[start..end];
        let rkeys = &self.res_keys[start..end];
        let gx = q.gx;
        let gy = q.gy;
        let gz = q.gz;
        let group_rkey = q.group_rkey;
        let desolv_sq = q.desolv_sq;
        let buried_sq = q.buried_sq;
        let mut vol = *volume;
        let mut cnt = *num_buried;

        for i in 0..xs.len() {
            let dx = xs[i] - gx;
            let dy = ys[i] - gy;
            let dz = zs[i] - gz;
            let sq = dx * dx + dy * dy + dz * dz;
            if sq < desolv_sq && rkeys[i] != group_rkey {
                let sq2 = sq * sq;
                let denom = if sq2 > MIN_DISTANCE_4TH { sq2 } else { MIN_DISTANCE_4TH };
                vol += vdw[i] / denom;
            }
            if sq < buried_sq && rkeys[i] != group_rkey {
                cnt += 1;
            }
        }
        *volume = vol;
        *num_buried = cnt;
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn scan_range_avx2(
        &self,
        start: usize,
        end: usize,
        q: &DesolvQuery,
        volume: &mut f64,
        num_buried: &mut u32,
    ) {
        use std::arch::x86_64::*;

        let xs = self.xs.as_ptr().add(start);
        let ys = self.ys.as_ptr().add(start);
        let zs = self.zs.as_ptr().add(start);
        let vdw = self.vdw.as_ptr().add(start);
        let rkeys = self.res_keys.as_ptr().add(start);
        let len = end - start;

        let vgx = _mm256_set1_pd(q.gx);
        let vgy = _mm256_set1_pd(q.gy);
        let vgz = _mm256_set1_pd(q.gz);
        let v_desolv = _mm256_set1_pd(q.desolv_sq);
        let v_buried = _mm256_set1_pd(q.buried_sq);
        let v_min4 = _mm256_set1_pd(MIN_DISTANCE_4TH);
        let v_rkey = _mm256_set1_epi64x(q.group_rkey as i64);

        let mut vol = *volume;
        let mut cnt = *num_buried;
        let mut i = 0usize;

        while i + 4 <= len {
            let dx = _mm256_sub_pd(_mm256_loadu_pd(xs.add(i)), vgx);
            let dy = _mm256_sub_pd(_mm256_loadu_pd(ys.add(i)), vgy);
            let dz = _mm256_sub_pd(_mm256_loadu_pd(zs.add(i)), vgz);
            let sq = _mm256_add_pd(
                _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
                _mm256_mul_pd(dz, dz),
            );
            let lt_desolv = _mm256_cmp_pd(sq, v_desolv, _CMP_LT_OQ);
            let lt_buried = _mm256_cmp_pd(sq, v_buried, _CMP_LT_OQ);
            let any_mask = _mm256_movemask_pd(_mm256_or_pd(lt_desolv, lt_buried));
            if any_mask != 0 {
                let rk = _mm256_loadu_si256(rkeys.add(i) as *const __m256i);
                let same = _mm256_castsi256_pd(_mm256_cmpeq_epi64(rk, v_rkey));
                let m_desolv = _mm256_andnot_pd(same, lt_desolv);
                let m_buried = _mm256_andnot_pd(same, lt_buried);
                let dm = _mm256_movemask_pd(m_desolv);
                if dm != 0 {
                    let sq2 = _mm256_mul_pd(sq, sq);
                    let denom = _mm256_max_pd(sq2, v_min4);
                    let contrib = _mm256_div_pd(_mm256_loadu_pd(vdw.add(i)), denom);
                    let mut c = [0.0f64; 4];
                    _mm256_storeu_pd(c.as_mut_ptr(), contrib);
                    // Accumulate in exact sequential atom order to match scalar rounding.
                    if dm & 1 != 0 { vol += c[0]; }
                    if dm & 2 != 0 { vol += c[1]; }
                    if dm & 4 != 0 { vol += c[2]; }
                    if dm & 8 != 0 { vol += c[3]; }
                }
                cnt += (_mm256_movemask_pd(m_buried) as u32).count_ones();
            }
            i += 4;
        }
        *volume = vol;
        *num_buried = cnt;
        if i < len {
            self.scan_range_scalar(start + i, end, q, volume, num_buried);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn scan_range_avx512(
        &self,
        start: usize,
        end: usize,
        q: &DesolvQuery,
        volume: &mut f64,
        num_buried: &mut u32,
    ) {
        use std::arch::x86_64::*;

        let xs = self.xs.as_ptr().add(start);
        let ys = self.ys.as_ptr().add(start);
        let zs = self.zs.as_ptr().add(start);
        let vdw = self.vdw.as_ptr().add(start);
        let rkeys = self.res_keys.as_ptr().add(start);
        let len = end - start;

        let vgx = _mm512_set1_pd(q.gx);
        let vgy = _mm512_set1_pd(q.gy);
        let vgz = _mm512_set1_pd(q.gz);
        let v_desolv = _mm512_set1_pd(q.desolv_sq);
        let v_buried = _mm512_set1_pd(q.buried_sq);
        let v_min4 = _mm512_set1_pd(MIN_DISTANCE_4TH);
        let v_rkey = _mm512_set1_epi64(q.group_rkey as i64);

        let mut vol = *volume;
        let mut cnt = *num_buried;
        let mut i = 0usize;

        while i + 8 <= len {
            let dx = _mm512_sub_pd(_mm512_loadu_pd(xs.add(i)), vgx);
            let dy = _mm512_sub_pd(_mm512_loadu_pd(ys.add(i)), vgy);
            let dz = _mm512_sub_pd(_mm512_loadu_pd(zs.add(i)), vgz);
            let sq = _mm512_add_pd(
                _mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                _mm512_mul_pd(dz, dz),
            );
            let lt_desolv = _mm512_cmp_pd_mask(sq, v_desolv, _CMP_LT_OQ);
            let lt_buried = _mm512_cmp_pd_mask(sq, v_buried, _CMP_LT_OQ);
            if (lt_desolv | lt_buried) != 0 {
                let rk = _mm512_loadu_si512(rkeys.add(i) as *const _);
                let diff = _mm512_cmpneq_epi64_mask(rk, v_rkey);
                let m_desolv = lt_desolv & diff;
                let m_buried = lt_buried & diff;
                if m_desolv != 0 {
                    let sq2 = _mm512_mul_pd(sq, sq);
                    let denom = _mm512_max_pd(sq2, v_min4);
                    let contrib = _mm512_maskz_div_pd(m_desolv, _mm512_loadu_pd(vdw.add(i)), denom);
                    let mut c = [0.0f64; 8];
                    _mm512_storeu_pd(c.as_mut_ptr(), contrib);
                    // Accumulate in exact sequential atom order to match scalar rounding.
                    let mut m = m_desolv;
                    while m != 0 {
                        let lane = m.trailing_zeros() as usize;
                        vol += c[lane];
                        m &= m - 1;
                    }
                }
                cnt += (m_buried as u32).count_ones();
            }
            i += 8;
        }
        *volume = vol;
        *num_buried = cnt;
        if i < len {
            self.scan_range_scalar(start + i, end, q, volume, num_buried);
        }
    }

    #[inline]
    fn scan_range(
        &self,
        start: usize,
        end: usize,
        q: &DesolvQuery,
        simd: CpuSimd,
        volume: &mut f64,
        num_buried: &mut u32,
    ) {
        match simd {
            #[cfg(target_arch = "x86_64")]
            CpuSimd::Avx512 => unsafe { self.scan_range_avx512(start, end, q, volume, num_buried) },
            #[cfg(target_arch = "x86_64")]
            CpuSimd::Avx2 => unsafe { self.scan_range_avx2(start, end, q, volume, num_buried) },
            _ => self.scan_range_scalar(start, end, q, volume, num_buried),
        }
    }

    pub fn compute_desolvation(&self, group: &mut Group, params: &Parameters) {
        let q = DesolvQuery {
            gx: group.center.x,
            gy: group.center.y,
            gz: group.center.z,
            group_rkey: make_res_key(group.chain_id, group.res_num),
            desolv_sq: params.desolv_cutoff * params.desolv_cutoff,
            buried_sq: params.buried_cutoff * params.buried_cutoff,
        };
        let simd = CpuSimd::active();

        let mut volume = 0.0;
        let mut num_buried = 0u32;

        if self.cell_spans.is_empty() {
            self.scan_range(0, self.xs.len(), &q, simd, &mut volume, &mut num_buried);
        } else {
            let max_sq = q.desolv_sq.max(q.buried_sq);
            for &(min_p, max_p, start, end) in &self.cell_spans {
                let dx = if q.gx < min_p.x {
                    min_p.x - q.gx
                } else if q.gx > max_p.x {
                    q.gx - max_p.x
                } else {
                    0.0
                };
                let dy = if q.gy < min_p.y {
                    min_p.y - q.gy
                } else if q.gy > max_p.y {
                    q.gy - max_p.y
                } else {
                    0.0
                };
                let dz = if q.gz < min_p.z {
                    min_p.z - q.gz
                } else if q.gz > max_p.z {
                    q.gz - max_p.z
                } else {
                    0.0
                };
                if dx * dx + dy * dy + dz * dz >= max_sq {
                    continue;
                }
                self.scan_range(start, end, &q, simd, &mut volume, &mut num_buried);
            }
        }

        group.num_volume = num_buried as f64;
        group.buried = calculate_weight(params, group.num_volume);
        let scale_factor =
            1.0 - (1.0 - params.desolv_surface_scaling) * (1.0 - group.buried);
        let vol_after = (volume - params.desolv_allowance).max(0.0);
        group.energy_volume =
            group.charge * params.desolv_prefactor * vol_after * scale_factor;
    }
}

#[inline]
pub fn calculate_weight(params: &Parameters, num_volume: f64) -> f64 {
    let w = (num_volume - params.n_min as f64) / ((params.n_max - params.n_min) as f64);
    w.clamp(0.0, 1.0)
}

#[inline]
pub fn calculate_pair_weight(params: &Parameters, num_volume1: f64, num_volume2: f64) -> f64 {
    let num_vol = num_volume1 + num_volume2;
    let num_min = (2 * params.n_min) as f64;
    let num_max = (2 * params.n_max) as f64;
    ((num_vol - num_min) / (num_max - num_min)).clamp(0.0, 1.0)
}

#[inline]
pub fn hydrogen_bond_energy(dist: f64, dpka_max: f64, cutoffs: [f64; 2], f_angle: f64) -> f64 {
    let value = if dist < cutoffs[0] {
        1.0
    } else if dist > cutoffs[1] {
        0.0
    } else {
        1.0 - (dist - cutoffs[0]) / (cutoffs[1] - cutoffs[0])
    };
    (dpka_max * value * f_angle).abs()
}

#[inline]
pub fn get_smallest_distance(
    atoms: &[Atom],
    list1: &[usize],
    list2: &[usize],
) -> Option<(usize, f64, usize)> {
    let mut best_sq = 1e6_f64;
    let mut best_pair: Option<(usize, usize)> = None;
    for &a1 in list1 {
        let p1 = atoms[a1].pos;
        for &a2 in list2 {
            let sq = squared_distance(p1, atoms[a2].pos);
            if sq < best_sq {
                best_sq = sq;
                best_pair = Some((a1, a2));
            }
        }
    }
    best_pair.map(|(a1, a2)| (a1, best_sq.sqrt(), a2))
}

#[inline]
pub fn check_buried(n1: f64, n2: f64) -> bool {
    !((n1 + n2 <= COMBINED_NUM_BURIED_MAX)
        && (n1 <= SEPARATE_NUM_BURIED_MAX || n2 <= SEPARATE_NUM_BURIED_MAX))
}

pub fn hydrogen_bond_interaction(
    conf: &Conformation,
    g1_idx: usize,
    g2_idx: usize,
    params: &Parameters,
) -> Option<f64> {
    let g1 = &conf.groups[g1_idx];
    let g2 = &conf.groups[g2_idx];
    let atoms1 = g1.get_interaction_atoms(g2, params);
    let atoms2 = g2.get_interaction_atoms(g1, params);
    let (closest1, mut dist, closest2) = get_smallest_distance(&conf.atoms, atoms1, atoms2)?;

    let dpka_max = params.sidechain_interaction;
    let cutoff = params.sidechain_cutoff(
        conf.atoms[closest1].group_type_id,
        conf.atoms[closest2].group_type_id,
    );
    if dist >= cutoff[1] {
        return None;
    }
    if conf.is_atom_within_bond_distance(g1.atom_id, g2.atom_id, params.min_bond_distance_for_hbonds)
    {
        return None;
    }

    let mut f_angle = 1.0;
    if params.is_angular(g2.type_id) {
        if conf.atoms[closest2].element == "H" && !conf.atoms[closest2].bonded.is_empty() {
            let heavy = conf.atoms[closest2].bonded[0];
            let (d, fa, _) = angle_distance_factors(
                conf.atoms[closest1].pos,
                conf.atoms[closest2].pos,
                conf.atoms[heavy].pos,
            );
            dist = d;
            f_angle = fa;
        } else {
            f_angle = 0.0;
        }
    } else if params.is_angular(g1.type_id) {
        if conf.atoms[closest1].element == "H" && !conf.atoms[closest1].bonded.is_empty() {
            let heavy = conf.atoms[closest1].bonded[0];
            let (d, fa, _) = angle_distance_factors(
                conf.atoms[closest2].pos,
                conf.atoms[closest1].pos,
                conf.atoms[heavy].pos,
            );
            dist = d;
            f_angle = fa;
        } else {
            f_angle = 0.0;
        }
    }

    if let Some(exc_val) = check_exceptions(conf, g1, g2, params) {
        return Some(exc_val);
    }

    Some(hydrogen_bond_energy(dist, dpka_max, cutoff, f_angle))
}

fn check_exceptions(
    conf: &Conformation,
    g1: &Group,
    g2: &Group,
    params: &Parameters,
) -> Option<f64> {
    match (g1.group_type.as_str(), g2.group_type.as_str()) {
        ("COO", "ARG") => Some(coo_arg_exception(conf, g1, g2, params)),
        ("ARG", "COO") => Some(coo_arg_exception(conf, g2, g1, params)),
        ("COO", "COO") => Some(coo_coo_exception(conf, g1, g2, params)),
        ("CYS", "CYS") => {
            if check_buried(g1.num_volume, g2.num_volume) {
                Some(params.cys_cys_exception)
            } else {
                None
            }
        }
        ("COO", "HIS") | ("HIS", "COO") => {
            if check_buried(g1.num_volume, g2.num_volume) {
                Some(params.coo_his_exception)
            } else {
                None
            }
        }
        ("OCO", "HIS") | ("HIS", "OCO") => {
            if check_buried(g1.num_volume, g2.num_volume) {
                Some(params.oco_his_exception)
            } else {
                None
            }
        }
        ("CYS", "HIS") | ("HIS", "CYS") => {
            if check_buried(g1.num_volume, g2.num_volume) {
                Some(params.cys_his_exception)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn coo_arg_exception(
    conf: &Conformation,
    g_coo: &Group,
    g_arg: &Group,
    params: &Parameters,
) -> f64 {
    let mut atoms_coo = g_coo.get_interaction_atoms(g_arg, params).to_vec();
    let mut atoms_arg = g_arg.get_interaction_atoms(g_coo, params).to_vec();
    let mut value_tot = 0.0;
    let arg_is_angular = params.is_angular(g_arg.type_id);

    for _ in 0..2 {
        let Some((c_coo, mut dist, c_arg)) =
            get_smallest_distance(&conf.atoms, &atoms_coo, &atoms_arg)
        else {
            continue;
        };
        let dpka_max = params.sidechain_interaction;
        let cutoff = params.sidechain_cutoff(
            conf.atoms[c_coo].group_type_id,
            conf.atoms[c_arg].group_type_id,
        );
        let mut f_angle = 1.0;
        if arg_is_angular && !conf.atoms[c_arg].bonded.is_empty() {
            let atom3 = conf.atoms[c_arg].bonded[0];
            let (d, fa, _) = angle_distance_factors(
                conf.atoms[c_coo].pos,
                conf.atoms[c_arg].pos,
                conf.atoms[atom3].pos,
            );
            dist = d;
            f_angle = fa;
        }
        value_tot += hydrogen_bond_energy(dist, dpka_max, cutoff, f_angle);
        if let Some(pos) = atoms_coo.iter().position(|&a| a == c_coo) {
            atoms_coo.remove(pos);
        }
        if let Some(pos) = atoms_arg.iter().position(|&a| a == c_arg) {
            atoms_arg.remove(pos);
        }
    }
    value_tot
}

fn coo_coo_exception(
    conf: &Conformation,
    g1: &Group,
    g2: &Group,
    params: &Parameters,
) -> f64 {
    let a1 = g1.get_interaction_atoms(g2, params);
    let a2 = g2.get_interaction_atoms(g1, params);
    let Some((c1, dist, c2)) = get_smallest_distance(&conf.atoms, a1, a2) else {
        return 0.0;
    };
    let cutoff = params.sidechain_cutoff(
        conf.atoms[c1].group_type_id,
        conf.atoms[c2].group_type_id,
    );
    let val = hydrogen_bond_energy(dist, params.sidechain_interaction, cutoff, 1.0);
    let weight = calculate_pair_weight(params, g1.num_volume, g2.num_volume);
    val * (1.0 + weight)
}

#[inline]
pub fn coulomb_energy(dist: f64, weight: f64, params: &Parameters) -> f64 {
    let diel = DIELECTRIC1 - (DIELECTRIC1 - DIELECTRIC2) * weight;
    let d = dist.max(params.coulomb_cutoff1);
    let scale = ((d - params.coulomb_cutoff2)
        / (params.coulomb_cutoff1 - params.coulomb_cutoff2))
        .clamp(0.0, 1.0);
    (PKA_SCALING1 / (diel * d) * scale).abs()
}

#[inline]
pub fn electrostatic_interaction(
    g1: &Group,
    g2: &Group,
    dist: f64,
    params: &Parameters,
) -> Option<f64> {
    if !(g1.titratable && g2.titratable) {
        return None;
    }
    if dist > params.coulomb_cutoff2 {
        return None;
    }
    if g1.num_volume + g2.num_volume < params.n_min as f64 {
        return None;
    }
    let weight = calculate_pair_weight(params, g1.num_volume, g2.num_volume);
    Some(coulomb_energy(dist, weight, params))
}

pub fn backbone_reorganization(conf: &mut Conformation, params: &Parameters) {
    let mut bbc_o_pos: Vec<Vec3> = Vec::new();
    let mut bbc_c_pos: Vec<Vec3> = Vec::new();
    for g in &conf.groups {
        if g.group_type == "BBC" && !g.interaction_atoms_for_acids.is_empty() {
            let o_idx = g.interaction_atoms_for_acids[0];
            bbc_o_pos.push(conf.atoms[o_idx].pos);
            bbc_c_pos.push(conf.atoms[g.atom_id].pos);
        }
    }
    if bbc_o_pos.is_empty() {
        return;
    }
    let flat_grid = FlatGrid::try_build(&bbc_o_pos, BACKBONE_DIST1);
    let hash_grid = if flat_grid.is_none() {
        Some(SpatialGrid::build(&bbc_o_pos, BACKBONE_DIST1))
    } else {
        None
    };
    let mut candidates: Vec<u32> = Vec::with_capacity(64);
    let dist1_sq = BACKBONE_DIST1 * BACKBONE_DIST1;

    for g in &mut conf.groups {
        if g.cysteine_bridge || !params.backbone_reorg_list.contains(g.residue_type.as_str()) {
            continue;
        }
        let weight = g.buried;
        let center = g.center;
        if let Some(fg) = &flat_grid {
            fg.query_cube(center, 1, &mut candidates);
        } else if let Some(hg) = &hash_grid {
            hg.query_cube(center, 1, &mut candidates);
        }
        let mut dpka = 0.0;
        for &ci in &candidates {
            let i = ci as usize;
            if squared_distance(center, bbc_o_pos[i]) >= dist1_sq {
                continue;
            }
            let (dist, f_angle, _) = angle_distance_factors(center, bbc_o_pos[i], bbc_c_pos[i]);
            if dist < BACKBONE_DIST1 && f_angle > FANGLE_MIN {
                let value = 1.0 - (dist - BACKBONE_DIST2) / (BACKBONE_DIST1 - BACKBONE_DIST2);
                dpka += PKA_SCALING2 * value.min(1.0);
            }
        }
        g.energy_local = dpka * weight;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::group::{Atom, Group, SmallBonds, TinyStr};
    use crate::params::Parameters;

    fn make_atom(res_num: i32, elem: &str, name: &str, pos: Vec3) -> Atom {
        Atom {
            name: TinyStr::from_str_trunc(name),
            numb: res_num,
            pos,
            res_num,
            res_name: TinyStr::from_str_trunc("ALA"),
            chain_id: b'A',
            is_hetatm: false,
            element: TinyStr::from_str_trunc(elem),
            icode: ' ',
            terminal: None,
            bonded: SmallBonds::new(),
            group_id: None,
            group_type_id: u16::MAX,
            cysteine_bridge: false,
            is_protonated: false,
            steric_num_lone_pairs_set: false,
            charge: 0.0,
            charge_set: false,
            steric_number: 0,
            number_of_lone_pairs: 0,
            number_of_protons_to_add: 0,
            num_pi_elec_2_3_bonds: 0,
            num_pi_elec_conj_2_3_bonds: 0,
            sybyl_type: TinyStr::from_str_trunc(""),
            sybyl_assigned: false,
        }
    }

    #[test]
    fn desolvation_simd_matches_scalar_exact_at_half_ulp_rounding_boundary() {
        // Exact 8-atom sequence O,O,O,O,O,N,C4,C4 at 3.0 A from a charge -1 group under
        // default PROPKA 3.5 parameters. Lane-wise vector reduction changes 0.45499999999999996
        // into 0.45500000000000007 (formatting 0.45 vs 0.46); sequential accumulation preserves
        // exact scalar bit-identity and formatted determinant output across all SIMD widths.
        let params = Parameters::default_propka35();
        let specs: [(&str, &str); 8] = [
            ("O", "O"),
            ("O", "O"),
            ("O", "O"),
            ("O", "O"),
            ("O", "O"),
            ("N", "N"),
            ("C", "CB"),
            ("C", "CB"),
        ];
        let atoms: Vec<Atom> = specs
            .iter()
            .enumerate()
            .map(|(idx, &(elem, name))| {
                make_atom((idx + 2) as i32, elem, name, Vec3::new(3.0, 0.0, 0.0))
            })
            .collect();
        let grp_atom = make_atom(1, "C", "CG", Vec3::new(0.0, 0.0, 0.0));
        let soa = HeavyAtomSoA::build(&atoms, &params);
        let q = DesolvQuery {
            gx: 0.0,
            gy: 0.0,
            gz: 0.0,
            group_rkey: make_res_key(b'A', 1),
            desolv_sq: params.desolv_cutoff * params.desolv_cutoff,
            buried_sq: params.buried_cutoff * params.buried_cutoff,
        };

        let eval_energy = |simd: CpuSimd| -> (f64, String, u32) {
            let mut vol = 0.0;
            let mut nb = 0u32;
            soa.scan_range(0, soa.xs.len(), &q, simd, &mut vol, &mut nb);
            let mut g = Group::new(&grp_atom, 0, "COO", None);
            g.charge = -1.0;
            g.center = Vec3::new(0.0, 0.0, 0.0);
            g.num_volume = nb as f64;
            g.buried = calculate_weight(&params, g.num_volume);
            let scale_factor =
                1.0 - (1.0 - params.desolv_surface_scaling) * (1.0 - g.buried);
            let vol_after = (vol - params.desolv_allowance).max(0.0);
            g.energy_volume = g.charge * params.desolv_prefactor * vol_after * scale_factor;
            (g.energy_volume, format!("{:6.2}", g.energy_volume), nb)
        };

        let (e_scalar, fmt_scalar, nb_scalar) = eval_energy(CpuSimd::Scalar);
        assert_eq!(fmt_scalar.trim(), "0.45", "scalar energy was {e_scalar:?}");

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let (e_avx2, fmt_avx2, nb_avx2) = eval_energy(CpuSimd::Avx2);
            assert_eq!(e_avx2.to_bits(), e_scalar.to_bits(), "avx2 {e_avx2:?} != scalar {e_scalar:?}");
            assert_eq!(fmt_avx2, fmt_scalar);
            assert_eq!(nb_avx2, nb_scalar);
        }

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512f") {
            let (e_512, fmt_512, nb_512) = eval_energy(CpuSimd::Avx512);
            assert_eq!(e_512.to_bits(), e_scalar.to_bits(), "avx512 {e_512:?} != scalar {e_scalar:?}");
            assert_eq!(fmt_512, fmt_scalar);
            assert_eq!(nb_512, nb_scalar);
        }
    }
}
