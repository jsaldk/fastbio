// Each generated module has the same batch ABI. No per-value dispatch.
use std::{fmt::Write as _, hint::black_box, time::Instant};
type Batch = fn(&[u64], &mut Vec<u8>);
type Case = (u64, [Batch; 3]);

fn next(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    *seed ^ (*seed >> 29)
}

fn inputs(max: u64, mode: &str, count: usize) -> Vec<u64> {
    let mut edges = vec![0, max, max - 1];
    for p in (0..20).map(|p| 10u64.pow(p)).chain((0..64).map(|p| 1u64 << p)) {
        if p <= max { edges.extend([p - 1, p, p + 1]); }
    }
    let mut seed = 833;
    (0..count).map(|i| {
        let v = next(&mut seed);
        let edge = edges[i % edges.len()];
        match mode {
            "single" => v % 10,
            "short" => v % 100,
            "long" => v & max,
            "edge" => edge,
            "mixed" => match i % 4 {
                0 => v % 100,
                1 => v % 100_000,
                2 => v % 100_000_000,
                _ => v & max,
            },
            _ => unreachable!(),
        }
    }).collect()
}

fn run(cases: &[Case], n: usize, rounds: usize) {
    let mut seed = 997;
    for (id, (max, batches)) in cases.iter().enumerate() {
        for mode in ["single", "short", "long", "edge", "mixed"] {
            let input = inputs(*max, mode, n);
            let mut reference = String::from("#");
            for x in &input { write!(reference, "{x}\t").unwrap(); }
            let mut out = Vec::with_capacity(n * 21 + 16);
            for f in batches {
                for _ in 0..2 {
                    out.clear();
                    out.push(b'#');
                    f(&input, &mut out);
                    assert!(out == reference.as_bytes(), "byte mismatch for {id} {mode}");
                }
            }
            for round in 0..rounds {
                let mut order = [0, 1, 2];
                for i in [2, 1] { order.swap(i, next(&mut seed) as usize % (i + 1)); }
                let mut ns = [0u128; 3];
                for idx in order {
                    out.clear();
                    out.push(b'#');
                    let f = batches[idx];
                    let start = Instant::now();
                    f(black_box(&input), black_box(&mut out));
                    black_box(out.as_slice());
                    ns[idx] = start.elapsed().as_nanos();
                }
                println!("{id} {mode} {round} {}{}{} {} {} {}", order[0],order[1],order[2],ns[0],ns[1],ns[2]);
            }
        }
    }
}
