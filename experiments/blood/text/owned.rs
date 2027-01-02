// Repeat the lossy UTF-8 test with owned results rather than a shared buffer.
// The callers can keep all strings alive together, so we do that here.
use std::hint::black_box;
use std::time::Instant;

fn batch<const V: u8>(src: &[Vec<u8>]) -> Vec<String> {
    src.iter().map(|field| match V {
        0 => String::from_utf8_lossy(field).into_owned(),
        1 => String::from_utf8(field.clone())
            .unwrap_or_else(|_| String::from_utf8_lossy(field).into_owned()),
        _ => std::str::from_utf8(field).map(str::to_owned)
            .unwrap_or_else(|_| String::from_utf8_lossy(field).into_owned()),
    }).collect()
}

fn ratio(mut data: Vec<f64>) -> f64 {
    data.sort_by(f64::total_cmp);
    data[data.len()/2]
}

fn main() {
    let count = 65536;
    let ops = [batch::<0>, batch::<1>, batch::<2>];
    println!("bytes\tinvalid_every\tdirect\tbackport\tvs_direct\twins_of_21");
    for width in [14, 54, 194] {
        for every in [0, 1000, 10, 1] {
            let input: Vec<_> = (0..count).map(|i| {
                let mut row = format!("ITEM_{i:08}_").into_bytes();
                row.resize(width, b'A'+ (i%26) as u8);
                if every != 0 && i % every == 0 { row[width - 1] = 0xff; }
                row
            }).collect();
            let expected = batch::<0>(&input);
            let mut rng = 4931823u64;
            let mut samples = Vec::new();
            for round in 0..23 {
                let mut times = [0f64; 3];
                let mut order = [0,1,2];
                for i in [2,1] {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    order.swap(i, ((rng >> 32) as usize) % (i+1));
                }
                for v in order {
                    let start = Instant::now();
                    let out = black_box(ops[v](black_box(&input)));
                    times[v] = start.elapsed().as_nanos() as f64;
                    assert_eq!(out,expected);
                }
                if round >= 2 { samples.push(times); }
            }
            let median = |a: usize, b: usize| ratio(samples.iter().map(|s| s[a]/s[b]).collect());
            let wins = samples.iter().filter(|s| s[0]>s[2]).count();
            println!("{width}\t{every}\t{:.4}\t{:.4}\t{:.4}\t{wins}", median(0,1),median(0,2),median(1,2));
        }
    }
}
