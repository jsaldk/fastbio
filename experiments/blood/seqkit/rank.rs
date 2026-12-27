/// First eight bytes of a key ordered like natural_cmp. Non-digits map
/// to themselves. A digit run maps to a marker in '0'..='9' encoding
/// significant length, the significant digits and the zero-padding count.
/// Large counts saturate and end the key. Always resolve ties with natural_cmp.
fn natural_rank(a: &[u8]) -> u64 {
    let (mut p, mut bits, mut key) = (0usize, 64u32, 0u64);
    while p < a.len() && bits > 0 {
        bits -= 8;
        if !a[p].is_ascii_digit() {
            key |= (a[p] as u64) << bits;
            p += 1;
            continue;
        }
        let start = p;
        while p < a.len() && a[p] == b'0' {
            p += 1;
        }
        let zeros = p - start;
        let first = p;
        while p < a.len() && a[p].is_ascii_digit() {
            p += 1;
        }
        let n = p - first;
        if n < 9 {
            key |= (48 + n as u64) << bits;
        } else {
            key |= 57 << bits;
            if bits == 0 {
                break;
            }
            bits -= 8;
            if n >= 264 {
                return key | (255 << bits);
            }
            key |= ((n - 9) as u64) << bits;
        }
        for &c in &a[first..p] {
            if bits == 0 {
                return key;
            }
            bits -= 8;
            key |= (c as u64) << bits;
        }
        if bits == 0 {
            break;
        }
        bits -= 8;
        if zeros >= 255 {
            return key | (255 << bits);
        }
        key |= (zeros as u64) << bits;
    }
    key
}
