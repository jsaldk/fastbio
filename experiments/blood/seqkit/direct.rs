pub fn natural_cmp(a: &[u8], b: &[u8]) -> Ordering {
    // Equal digit runs always consume the same number of bytes, even with
    // zero padding. Only the run touching the first difference can matter.
    let n = a.len().min(b.len());
    let mut i = 0;
    while n - i >= 8 {
        let x = u64::from_le_bytes(a[i..i + 8].try_into().unwrap());
        let y = u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        if x != y {
            i += ((x ^ y).trailing_zeros() / 8) as usize;
            break;
        }
        i += 8;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    if i == n {
        return a.len().cmp(&b.len());
    }
    let (x, y) = (a[i], b[i]);
    if !x.is_ascii_digit() || !y.is_ascii_digit() {
        // Extending a shared number wins even against a larger non-digit.
        if i > 0 && a[i - 1].is_ascii_digit() && x.is_ascii_digit() != y.is_ascii_digit() {
            return x.is_ascii_digit().cmp(&y.is_ascii_digit());
        }
        return x.cmp(&y);
    }

    fn end(s: &[u8], mut p: usize) -> usize {
        while p < s.len() && s[p].is_ascii_digit() {
            p += 1;
        }
        p
    }
    let ea = end(a, i + 1);
    let eb = end(b, i + 1);
    if ea == eb {
        return x.cmp(&y);
    }
    let by_width = ea.cmp(&eb);
    let longer_first = if ea > eb { x } else { y };
    if longer_first != b'0' {
        return by_width;
    }
    // A longer suffix beginning with zero may still be a smaller number.
    // Check whether a nonzero digit has already appeared in this run.
    let mut p = i;
    while p > 0 && a[p - 1] == b'0' {
        p -= 1;
    }
    if p > 0 && a[p - 1].is_ascii_digit() {
        return by_width;
    }
    fn significant(digits: &[u8]) -> &[u8] {
        let zeros = digits.iter().take_while(|&&d| d == b'0').count();
        &digits[zeros..]
    }
    let sa = significant(&a[i..ea]);
    let sb = significant(&b[i..eb]);
    sa.len()
        .cmp(&sb.len())
        .then_with(|| sa.cmp(sb))
        .then(by_width)
}
