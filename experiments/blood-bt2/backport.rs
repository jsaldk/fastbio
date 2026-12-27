// SPDX-License-Identifier: GPL-3.0-only
// Port of the Blood command's two-stage suffix sort. The Rust command
// continues to use its own parser and index serializers.
fn blood_suffixes(text: &[u8]) -> Vec<u32> {
    let n = text.len() + 1;
    let mut count = vec![0usize; 65_536];
    let mut word = u32::MAX;
    count[65_535] = 1;
    for &c in text.iter().rev() {
        word = (word >> 2) | ((c as u32) << 30);
        count[(word >> 16) as usize] += 1;
    }
    let mut top = 0;
    for entry in &mut count {
        if *entry > 128 {
            return blood_doubled(text);
        }
        top += *entry;
        *entry = top;
    }
    // Padding with T preserves the $ > T convention if positions break
    // ties in ascending order for the suffixes under 16 bases long.
    let mut slots = vec![0u64; n];
    word = u32::MAX;
    for i in (0..n).rev() {
        if i < text.len() {
            word = (word >> 2) | ((text[i] as u32) << 30);
        }
        let offset = &mut count[(word >> 16) as usize];
        *offset -= 1;
        slots[*offset] = ((word as u64) << 32) | i as u64;
    }
    let mut end = n;
    for &start in count.iter().rev() {
        for j in start + 1..end {
            let v = slots[j];
            let mut at = j;
            while at > start && slots[at - 1] > v {
                slots[at] = slots[at - 1];
                at -= 1;
            }
            slots[at] = v;
        }
        end = start;
    }
    let mut sa = Vec::with_capacity(n);
    let mut start = 0;
    while start < n {
        end = start + 1;
        while end < n && (slots[end] >> 32) == (slots[start] >> 32) {
            end += 1;
        }
        for &slot in &slots[start..end] {
            let v = slot as u32;
            let mut at = sa.len();
            sa.push(v);
            while at > start {
                let prev = sa[at - 1];
                let mut off = 16;
                while v as usize + off < text.len() && prev as usize + off < text.len()
                    && text[v as usize + off] == text[prev as usize + off]
                {
                    off += 1;
                    if off == 128 {
                        return blood_doubled(text);
                    }
                }
                if v as usize + off >= text.len() || (prev as usize + off < text.len()
                    && text[v as usize + off] > text[prev as usize + off])
                {
                    break;
                }
                sa[at] = prev;
                at -= 1;
            }
            sa[at] = v;
        }
        start = end;
    }
    sa
}

// Fallback with a unique highest terminal, including the empty suffix.
fn blood_doubled(text: &[u8]) -> Vec<u32> {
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
