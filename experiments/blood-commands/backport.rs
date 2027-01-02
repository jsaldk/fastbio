mod indexes;
mod protein;
use std::{
    env, fs,
    io::{self, Write},
};

fn base(b: u8) -> usize {
    match b.to_ascii_uppercase() {
        b'A' => 0,
        b'C' => 1,
        b'G' => 2,
        b'T' => 3,
        _ => 4,
    }
}
fn interval(out: &mut Vec<u8>, a: usize, b: usize) {
    writeln!(out, "{a} - {b}").unwrap()
}

fn segment(seq: &[usize], off: usize, out: &mut Vec<u8>) {
    if seq.len() < 3 {
        return;
    }
    let mut count = [0usize; 64];
    let mut tri = [0usize; 64];
    let mut previous = [[0usize; 4]; 64];
    let mut latest = 0;
    let mut best = [(0usize, 0usize); 64];
    let (mut left, mut pairs) = (0, 0usize);
    let mut current: Option<(usize, usize)> = None;
    let n = seq.len() - 2;
    for t in 0..n + 62 {
        if t >= 62 {
            let at = left & 63;
            let (_, d) = best[at];
            if d != 0 {
                let stop = left + d + 2;
                current = Some(match current {
                    Some((lo, hi)) if left <= hi + 1 => (lo, hi.max(stop)),
                    last => {
                        if let Some((lo, hi)) = last {
                            interval(out, off + lo, off + hi)
                        }
                        (left, stop)
                    }
                });
                best[at] = (0, 0);
            }
            count[tri[at]] -= 1;
            pairs -= count[tri[at]];
            left += 1;
        }
        if t >= n {
            continue;
        }
        let x = seq[t] * 16 + seq[t + 1] * 4 + seq[t + 2];
        tri[t & 63] = x;
        pairs += count[x];
        count[x] += 1;
        // Any suffix passing level 20 contains at least five copies
        // of some triplet. Keep the latest possible 1-based start.
        latest = latest.max(previous[x][0]);
        let [_, b, c, d] = previous[x];
        previous[x] = [b, c, d, t + 1];
        if count[x] == 1 || latest <= left || pairs <= 2 * (t + 1 - latest) {
            continue;
        }
        let mut bins = [0usize; 64];
        let (mut top, mut den, mut r) = (2, 1, 0usize);
        for j in (left..=t).rev() {
            let k = j & 63;
            let v = tri[k];
            r += bins[v];
            bins[v] += 1;
            let (a, b) = best[k];
            if b != 0 && a * den > top * b {
                (top, den) = (a, b)
            }
            let d = t - j;
            if r > 2 * d && r * den >= top * d {
                best[k] = (r, d);
                (top, den) = (r, d);
            }
        }
    }
    if let Some((a, b)) = current {
        interval(out, off + a, off + b)
    }
}

fn dust(seq: &[u8], out: &mut Vec<u8>) {
    let mut part = Vec::with_capacity(seq.len());
    let (mut p, mut first, mut ordinal) = (0, 0, 0u64);
    while p < seq.len() {
        let b = base(seq[p]);
        if b < 4 {
            part.push(b);
            p += 1;
            continue;
        }
        let a = p;
        while p < seq.len() && base(seq[p]) == 4 {
            p += 1
        }
        if p - a > 64 {
            segment(&part, first, out);
            interval(out, a, p - 1);
            part.clear();
            first = p;
        } else {
            for _ in a..p {
                ordinal += 1;
                let mut z = ordinal.wrapping_mul(0x9E3779B97F4A7C15);
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
                part.push(((z ^ (z >> 31)) & 3) as usize);
            }
        }
    }
    segment(&part, first, out);
}

#[derive(Default)]
struct Counts {
    k: usize,
    low: u64,
    high: u64,
    extend: u64,
    trigger: u64,
    scores: Vec<u64>,
}
fn counts(hist: &str) -> Counts {
    let mut c = Counts::default();
    for line in hist
        .lines()
        .filter(|s| !s.is_empty() && !s.starts_with('#'))
    {
        if c.k == 0 {
            c.k = line.parse().unwrap();
            assert!((1..=12).contains(&c.k));
            c.scores = vec![0; 1 << (2 * c.k)];
            continue;
        }
        let (key, n) = line.split_once(' ').unwrap();
        let v = n.parse().unwrap();
        match key {
            ">t_low" => c.low = v,
            ">t_high" => c.high = v,
            ">t_extend" => c.extend = v,
            ">t_threshold" => c.trigger = v,
            _ => {
                let x = usize::from_str_radix(key, 16).unwrap();
                let rc = (0..c.k).fold(0, |acc, i| acc * 4 + (3 ^ ((x >> (2 * i)) & 3)));
                c.scores[x] = v;
                c.scores[rc] = v;
            }
        }
    }
    assert!(hist.is_empty() || (c.k > 0 && c.high > 0));
    c
}

fn window(seq: &[u8], c: &Counts, out: &mut Vec<u8>) {
    let mask = (1 << (2 * c.k)) - 1;
    let (mut clean, mut code, mut sum, mut end) = (0, 0, 0u64, 0);
    let mut ring = [0; 5];
    let mut trigger = None;
    for (pos, &x) in seq.iter().enumerate() {
        let b = base(x);
        if b == 4 {
            clean = 0;
            sum = 0;
            continue;
        }
        clean += 1;
        code = ((code << 2) | b) & mask;
        if clean < c.k {
            continue;
        }
        let v = c.scores[code];
        let score = if v < c.low {
            c.low.div_ceil(2)
        } else {
            v.min(c.high)
        };
        if clean >= c.k + 5 {
            sum -= ring[pos % 5]
        }
        sum += score;
        ring[pos % 5] = score;
        if clean < c.k + 4 || sum < c.extend * 5 {
            continue;
        }
        let start = pos - (c.k + 3);
        if start > end + 1 {
            if let Some((a, b)) = trigger.take() {
                interval(out, a, b)
            }
        }
        end = pos;
        if sum >= c.trigger * 5 {
            trigger.get_or_insert((start, pos)).1 = pos;
        }
    }
    if let Some((a, b)) = trigger {
        interval(out, a, b)
    }
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let mode = args[1].as_str();
    let tail: Vec<&str> = args[2..].iter().map(String::as_str).collect();
    let (source, outpath, histogram) = match (mode, tail.as_slice()) {
        ("snap", ["index", src, ".", "-t", "1", "--simd", "scalar"]) => {
            return indexes::snap(&fs::read(src).unwrap())
        }
        ("kaiju", ["mkbwt", "-n", "1", "-a", "DNA", "-o", "index", src]) => {
            return indexes::kaiju(&fs::read(src).unwrap())
        }
        ("kaiju", ["kaijup", "-a", "mem", "-f", db, "-i", src, "-z", "1", "-o", dest]) => {
            let out = protein::proteins(&fs::read(src).unwrap(), &fs::read(db).unwrap());
            return fs::write(dest, out).unwrap();
        }
        ("sga", ["preprocess", src]) => (src, None, None),
        ("blastmask", ["--program", "dustmasker", "-in", src, "-t", "1"]) => (src, None, None),
        ("blastmask", ["--program", "dustmasker", "-in", src, "-out", file, "-t", "1"]) => {
            (src, Some(file), None)
        }
        ("windowmasker", ["-ustat", hist, "-in", src, "-t", "1"]) => (src, None, Some(hist)),
        ("windowmasker", ["-ustat", hist, "-in", src, "-out", file, "-t", "1"]) => {
            (src, Some(file), Some(hist))
        }
        _ => panic!("unsupported command"),
    };
    let data = fs::read(source).unwrap();
    let c = histogram
        .map(|path| {
            let h = fs::read_to_string(path).unwrap();
            assert!(!h.is_empty());
            counts(&h)
        })
        .unwrap_or_default();
    let mut out = Vec::new();
    let mut header = None;
    let mut seq = Vec::new();
    let mut emit = |head: &[u8], s: &[u8]| {
        if mode == "sga" {
            if s.len() < 40 || s.iter().any(|&b| base(b) == 4) {
                return;
            }
            out.extend_from_slice(head.split(|&b| b == b' ' || b == b'\t').next().unwrap());
            out.push(b'\n');
            out.extend(s.iter().map(u8::to_ascii_uppercase));
            out.push(b'\n');
        } else {
            out.extend_from_slice(head);
            out.push(b'\n');
            if mode == "blastmask" {
                dust(s, &mut out)
            } else {
                window(s, &c, &mut out)
            }
        }
    };
    for raw in data.split(|&b| b == b'\n') {
        let line = raw.strip_suffix(b"\r").unwrap_or(raw);
        if line.starts_with(b">") {
            if let Some(h) = header.replace(line) {
                emit(h, &seq)
            }
            seq.clear();
        } else {
            seq.extend(line.iter().copied().filter(|&b| mode == "sga" || b > 32))
        }
    }
    if let Some(h) = header {
        emit(h, &seq)
    }
    if let Some(file) = outpath {
        fs::write(file, out).unwrap()
    } else {
        io::stdout().write_all(&out).unwrap()
    }
}
