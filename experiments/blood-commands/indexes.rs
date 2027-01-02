use super::base;
use std::fs;

fn put4(out: &mut Vec<u8>, v: usize) {
    out.extend_from_slice(&u32::try_from(v).unwrap().to_le_bytes())
}
fn put8(out: &mut Vec<u8>, v: usize) {
    out.extend_from_slice(&(v as u64).to_le_bytes())
}

fn reference(input: &[u8], pad: usize) -> (Vec<&[u8]>, Vec<usize>, Vec<u8>) {
    let (mut names, mut offsets, mut seq) = (Vec::new(), Vec::new(), Vec::new());
    for line in input.split(|&v| v == 10) {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if let Some(name) = line.strip_prefix(b">") {
            if !names.is_empty() {
                seq.resize(seq.len() + pad, 4)
            }
            names.push(name);
            offsets.push(seq.len());
        } else {
            seq.extend(
                line.iter()
                    .filter(|&&b| pad > 0 || b > 32)
                    .map(|&b| base(b) as u8),
            );
        }
    }
    assert!(!names.is_empty());
    seq.resize(seq.len() + pad, 4);
    offsets.push(seq.len());
    (names, offsets, seq)
}

fn seed_hash(x: u64) -> u64 {
    let mut z = x.wrapping_mul(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

pub fn snap(input: &[u8]) {
    let (names, offsets, seq) = reference(input, 500);
    let mut keys = Vec::with_capacity(seq.len());
    let mut key = 0u64;
    let mut valid = 0;
    assert!(seq.len() <= 1 << 24);
    for (pos, &b) in seq.iter().enumerate() {
        if b >= 4 {
            valid = 0;
            continue;
        }
        key = ((key << 2) | b as u64) & 0xffffffffff;
        valid += 1;
        if valid >= 20 {
            keys.push((key << 24) | ((pos - 19) as u64))
        }
    }
    keys.sort_unstable();
    let groups = || keys.chunk_by(|a, b| a >> 24 == b >> 24);
    let entries = groups().count();
    let size = (entries * 13).div_ceil(10).max(16);
    let mut slots = vec![u64::MAX; size];
    let mut extra = Vec::new();
    for single in [true, false] {
        for group in groups().filter(|g| (g.len() == 1) == single) {
            let hash = seed_hash(group[0] >> 24);
            let mut slot = ((hash as u128 * size as u128) >> 64) as usize;
            while slots[slot] != u64::MAX {
                slot = (slot + 1) % size
            }
            let value = if single {
                group[0] & 0xffffff
            } else {
                let v = 0x80000000 | ((extra.len() / 4) as u64);
                put4(&mut extra, group.len());
                for &it in group {
                    put4(&mut extra, (it & 0xffffff) as usize)
                }
                v
            };
            slots[slot] = (hash & 0xffffffff00000000) | value;
        }
    }
    let mut out = b"SNAPFAST".to_vec();
    for v in [2, 20, names.len(), 500] {
        put4(&mut out, v)
    }
    for v in [seq.len(), size, extra.len() / 4, entries, keys.len()] {
        put8(&mut out, v)
    }
    for (i, &name) in names.iter().enumerate() {
        put4(&mut out, name.len());
        out.extend_from_slice(name);
        put8(&mut out, offsets[i]);
        put8(&mut out, offsets[i + 1] - offsets[i] - 500);
    }
    out.resize(out.len().next_multiple_of(8), 0);
    out.extend_from_slice(&seq);
    out.resize(out.len().next_multiple_of(8), 0);
    for slot in slots {
        out.extend_from_slice(&slot.to_le_bytes())
    }
    out.extend_from_slice(&extra);
    eprintln!("[snap-fast] index: seed=20 slack=0.3 threads=1 simd=scalar device=Cpu");
    fs::write("snap_fast.idx", out).unwrap();
    eprintln!(
        "[snap-fast] indexed {} chroms, {} bp, {} unique seeds, {} hits -> .",
        names.len(),
        seq.len(),
        entries,
        keys.len()
    );
}

fn suffixes(mut rank: Vec<usize>) -> Vec<usize> {
    let n = rank.len();
    let mut order: Vec<_> = (0..n).collect();
    let mut tmp = vec![0; n];
    let mut next = vec![0; n];
    let mut bucket = vec![0; n + 8];
    let mut width = 1;
    while width < n {
        for step in [width, 0] {
            let key = |i: usize| rank.get(i + step).copied().unwrap_or(0);
            bucket.fill(0);
            for i in 0..n {
                bucket[key(i)] += 1
            }
            let mut start = 0;
            for x in &mut bucket {
                let n = *x;
                *x = start;
                start += n
            }
            for &pos in &order {
                let b = &mut bucket[key(pos)];
                tmp[*b] = pos;
                *b += 1;
            }
            std::mem::swap(&mut tmp, &mut order);
        }
        let mut last = None;
        let mut groups = 0;
        for &pos in &order {
            let pair = (rank[pos], rank.get(pos + width).copied().unwrap_or(0));
            if last != Some(pair) {
                groups += 1
            }
            last = Some(pair);
            next[pos] = groups;
        }
        if groups == n {
            break;
        }
        std::mem::swap(&mut next, &mut rank);
        width *= 2;
    }
    order
}

pub fn kaiju(data: &[u8]) {
    let (names, offsets, seq) = reference(data, 0);
    let count = names.len();
    let n = seq.len() + count;
    let mut ranks = Vec::with_capacity(n);
    let mut owner = Vec::with_capacity(n);
    let mut longest = 0;
    for i in 0..count {
        let len = offsets[i + 1] - offsets[i];
        longest = longest.max(len);
        ranks.extend(
            seq[offsets[i]..offsets[i + 1]]
                .iter()
                .map(|&v| count + 1 + v as usize),
        );
        ranks.push(i + 1);
        owner.resize(ranks.len(), i);
    }
    let order = suffixes(ranks);
    let mut ids = Vec::with_capacity(count);
    let mut by_id = vec![0; count];
    let mut bwt = Vec::new();
    put8(&mut bwt, n);
    put4(&mut bwt, count);
    put4(&mut bwt, 6);
    bwt.extend_from_slice(b"*ACGTN");
    for &pos in &order {
        let i = owner[pos];
        if pos == offsets[i] + i {
            by_id[i] = ids.len();
            ids.push(i);
            bwt.push(0);
        } else {
            bwt.push(1 + seq[pos - i - 1])
        }
    }
    let sbits = count.ilog2() as usize + 1;
    let pbits = (usize::BITS - longest.leading_zeros()) as usize;
    let width = (sbits + pbits).div_ceil(8);
    let mut file = Vec::new();
    put8(&mut file, n);
    put8(&mut file, (n - 1) / 32 - (count - 1) / 32);
    for v in [5, width, sbits, pbits] {
        put4(&mut file, v)
    }
    put8(&mut file, (1 << pbits) - 1);
    put8(&mut file, 31);
    put4(&mut file, count);
    for &i in &ids {
        let token = names[i].split(|&b| b == 32 || b == 9).next().unwrap();
        let k = token.len().min(255);
        file.push(k as u8);
        file.extend_from_slice(&token[..k]);
    }
    for &i in &ids {
        put4(&mut file, i)
    }
    for &i in &ids {
        put8(&mut file, offsets[i + 1] - offsets[i])
    }
    for row in (count.next_multiple_of(32)..n).step_by(32) {
        let pos = order[row];
        let i = owner[pos];
        let value = (by_id[i] << pbits) | (pos - offsets[i] - i);
        file.extend_from_slice(&value.to_be_bytes()[8 - width..]);
    }
    fs::write("index.bwt", bwt).unwrap();
    fs::write("index.sa", file).unwrap();
}
