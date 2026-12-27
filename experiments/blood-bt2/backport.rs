// SPDX-License-Identifier: GPL-3.0-only
// The same cyclic doubling used by the standalone Blood binary. Replace
// the suffix sorter in a scratch copy of the Rust command, leaving its
// proven file serializers, command parser and reference reader intact.
fn blood_suffixes(text: &[u8]) -> Vec<u32> {
    let n = text.len() + 1;
    let mut count = vec![0usize; n.max(5)];
    let mut rank = Vec::with_capacity(n);
    rank.extend(text.iter().map(|&x| x as usize));
    rank.push(4);
    for &r in &rank {
        count[r] += 1;
    }
    for i in 1..5 {
        count[i] += count[i - 1];
    }
    let mut sa = vec![0u32; n];
    for (p, &v) in rank.iter().enumerate() {
        count[v] -= 1;
        sa[count[v]] = p as u32;
    }
    let mut classes = 5;
    let mut width = 1;
    let mut next = vec![0usize; n];
    while width < n {
        count[..classes].fill(0);
        for (&q, slot) in sa.iter().zip(&mut next) {
            let q = q as usize;
            *slot = if q >= width { q - width } else { q + n - width };
            count[rank[*slot]] += 1;
        }
        for i in 1..classes {
            count[i] += count[i - 1];
        }
        for &p in next.iter().rev() {
            let slot = &mut count[rank[p]];
            *slot -= 1;
            sa[*slot] = p as u32;
        }
        classes = 1;
        next[sa[0] as usize] = 0;
        let second = |p: usize| {
            let q = p + width;
            rank[if q >= n { q - n } else { q }]
        };
        for pair in sa.windows(2) {
            let a = pair[0] as usize;
            let b = pair[1] as usize;
            if rank[a] != rank[b] || second(a) != second(b) {
                classes += 1;
            }
            next[b] = classes - 1;
        }
        if classes == n {
            break;
        }
        std::mem::swap(&mut rank, &mut next);
        width *= 2;
    }
    sa
}
