//! Micro-benchmark of the hash probe loop: `probe_bench <hash.k2d> [n]`.
use kraken2_fast::db::{murmur3, CompactHashTable};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t = CompactHashTable::load(&a[1], 8, false);
    let n: usize = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(10_000_000);
    let mut x = 0x2545F4914F6CDD1Du64;
    let keys: Vec<u64> = (0..n).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x & ((1 << 62) - 1) }).collect();
    let t0 = Instant::now();
    let hc: Vec<u64> = keys.iter().map(|&k| murmur3(k)).collect();
    let idx: Vec<u64> = hc.iter().map(|&h| t.fmod.rem(h)).collect();
    println!("hash+mod   {:.2} ns/key", t0.elapsed().as_nanos() as f64 / n as f64);
    for dist in [0usize, 8, 16, 24, 32, 48, 64] {
        let t0 = Instant::now();
        let mut s = 0u64;
        for j in 0..n {
            if dist > 0 { if let Some(&p) = idx.get(j + dist) { t.prefetch(p); } }
            s += t.get_from(hc[j], idx[j]) as u64;
        }
        println!("probe d={:<3} {:.2} ns/key (sum {})", dist, t0.elapsed().as_nanos() as f64 / n as f64, s);
    }
    for lvl in ["scalar", "avx2", "avx512"] {
        std::env::set_var("KRAKEN2_FAST_SIMD", lvl);
        let mut out = vec![0u32; n];
        let t0 = Instant::now();
        unsafe {
            extern "C" {
                fn k2f_probe_scalar(t: *const u32, c: u64, vb: u32, hc: *const u64, idx: *const u64, out: *mut u32, n: usize);
                fn k2f_probe_avx2(t: *const u32, c: u64, vb: u32, hc: *const u64, idx: *const u64, out: *mut u32, n: usize);
                fn k2f_probe_avx512(t: *const u32, c: u64, vb: u32, hc: *const u64, idx: *const u64, out: *mut u32, n: usize);
            }
            let f = match lvl { "scalar" => k2f_probe_scalar, "avx2" => k2f_probe_avx2, _ => k2f_probe_avx512 };
            f(t.cells, t.capacity, t.value_bits, hc.as_ptr(), idx.as_ptr(), out.as_mut_ptr(), n);
        }
        let s: u64 = out.iter().map(|&v| v as u64).sum();
        println!("C {:<7} {:.2} ns/key (sum {})", lvl, t0.elapsed().as_nanos() as f64 / n as f64, s);
    }
    let t0 = Instant::now();
    let mut s = 0u64;
    for &i in idx.iter().take(n) { s += t.cell(i) as u64; }
    println!("1-load seq {:.2} ns/key (sum {})", t0.elapsed().as_nanos() as f64 / n as f64, s);
}
