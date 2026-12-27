
#[cfg(test)]
mod natural_order_tests {
    use super::{natural_cmp, natural_rank};
    use std::cmp::Ordering;

    #[test]
    fn decimal_ties_and_runs() {
        let cases: &[(&[u8], &[u8])] = &[
            (b"0", b"00"), (b"x9", b"x10"), (b"A02", b"A010"),
            (b"x1b", b"x10"), (b"009", b"10"), (b"x109", b"x1000"),
            (b"x1z", b"x01a"), (b"z", b"z\x00"), (b"/", b"0"), (b"9", b":"),
            (b"abcdefgh999", b"abcdefgh1000"), (b"\x80", b"\xff"),
        ];
        for &(a, b) in cases {
            assert_eq!(natural_cmp(a, b), Ordering::Less);
            assert_eq!(natural_cmp(b, a), Ordering::Greater);
            assert!(natural_rank(a) <= natural_rank(b));
        }
    }

    #[test]
    fn truncated_ranks_never_reverse_numeric_order() {
        let mut keys = Vec::new();
        for n in [7, 8, 9, 10, 254, 255, 256, 263, 264, 265, 1000] {
            for digit in [b'0', b'9'] {
                let mut key = vec![digit; n];
                key.extend_from_slice(b"1z");
                keys.push(key);
            }
        }
        for a in &keys {
            for b in &keys {
                let order = natural_cmp(a, b);
                assert_eq!(natural_rank(a).cmp(&natural_rank(b)).then(order), order);
            }
        }
    }
}
