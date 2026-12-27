// Adapted from Anomaly Blood 0.0.24 std.swar_pack_8 (MIT, see BLOOD-LICENSE.txt).
// First split into two 4-digit halves. Parallel constant divisions by 100
// and 10 expand them into 4 pairs and finally 8 separate ASCII bytes.
#[inline]
fn decimal_block(x: u32) -> u64 {
    debug_assert!(x < 100_000_000);
    let halves = u64::from(x / 10_000) | (u64::from(x % 10_000) << 32);
    let hundreds = ((halves * 5243) >> 19) & 0x007f_0000_007f;
    let pairs = (halves << 16) - hundreds * ((100 << 16) - 1);
    let tens = ((pairs * 103) >> 10) & 0x000f_000f_000f_000f;
    (pairs << 8) - tens * ((10 << 8) - 1) + 0x3030_3030_3030_3030
}

#[inline]
fn decimal_head(out: &mut Vec<u8>, v: u64) {
    if v < 10 {
        out.push(b'0' + v as u8);
    } else if v < 100 {
        let x = v as u8;
        out.extend_from_slice(&[b'0' + x / 10, b'0' + x % 10]);
    } else {
        let x = v as u32;
        // The bit length predicts the decimal length to within one digit.
        const POW: [u32; 9] = [
            1, 10, 100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000,
        ];
        let k = (((32 - x.leading_zeros()) * 1233) >> 12) as usize;
        let skip = 8 - (k + usize::from(x >= POW[k]));
        let packed = decimal_block(x) >> (skip * 8);
        out.extend_from_slice(&packed.to_le_bytes());
        out.truncate(out.len() - skip);
    }
}

/// Append the decimal digits of an unsigned integer, with no leading zeros.
#[inline]
pub fn push_u64(out: &mut Vec<u8>, v: u64) {
    if v < 100_000_000 {
        decimal_head(out, v);
    } else {
        let hi = v / 100_000_000;
        if hi >= 100_000_000 {
            decimal_head(out, hi / 100_000_000);
            out.extend_from_slice(&decimal_block((hi % 100_000_000) as u32).to_le_bytes());
        } else {
            decimal_head(out, hi);
        }
        out.extend_from_slice(&decimal_block((v % 100_000_000) as u32).to_le_bytes());
    }
}

#[test]
fn push_u64_preserves_prefix_and_matches_display() {
    fn check(x: u64) {
        let mut bytes = vec![b'#'];
        push_u64(&mut bytes, x);
        assert_eq!(bytes, format!("#{x}").as_bytes());
    }
    for p in (0..20).map(|k| 10u64.pow(k)).chain((0..64).map(|k| 1u64 << k)) {
        for x in [p - 1, p, p + 1] {
            check(x);
        }
    }
    check(u64::MAX);
    let mut x = 1u64;
    for _ in 0..10_000 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
        check(x);
    }
}
