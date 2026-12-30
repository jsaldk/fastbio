//! Optional FFT-NS-2 rescoring. The gap-block carry identity is described in
//! https://github.com/yih0nk/fast-mafft/blob/main/CHANGES.md. One bit per
//! column addresses the existing compressed residue codes by prefix rank.

use super::{MsaDistance, ScoredRow};

// At most one i32 contribution per input column, including gap penalties.
// Even the worst possible partial sum fits exactly in f64 at this width.
const MAX_WIDTH: usize = 1 << 22;

pub(super) fn prepare(len: usize, positions: &[u32]) -> Box<[u64]> {
    // Limit auxiliary storage to two bytes per residue, with no dense
    // allocation for sparse rows or alignments beyond the arithmetic bound.
    if len > MAX_WIDTH || len < 64 || positions.len() < len.div_ceil(64) * 4 {
        return Box::default();
    }
    let mut mask = vec![0u64; len.div_ceil(64)];
    for &p in positions {
        mask[p as usize / 64] |= 1u64 << (p % 64);
    }
    mask.into_boxed_slice()
}

#[inline]
fn ends(row: u64, other: u64, carry: &mut u64) -> i64 {
    // A residue in the other row seeds a carry inside each gap block.
    // Common gaps propagate it without starting one. The first residue in
    // this row receives the carry and counts one run. Padding is all gaps.
    let gaps = !row;
    let sum = gaps as u128 + (gaps & other) as u128 + *carry as u128;
    *carry = (sum >> 64) as u64;
    (sum as u64 & row).count_ones() as i64
}

pub(super) fn score(ctx: &MsaDistance<'_>, a: &ScoredRow, b: &ScoredRow) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("popcnt") {
        // SAFETY: checked before entering the specialized function.
        return unsafe { popcnt_score(ctx, a, b) };
    }
    inner(ctx, a, b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
// SAFETY: SIMD/raw-pointer kernel guarded by runtime CPUID feature detection and caller length bounds.
unsafe fn popcnt_score(ctx: &MsaDistance<'_>, a: &ScoredRow, b: &ScoredRow) -> f64 {
    inner(ctx, a, b)
}

#[inline(always)]
fn inner(ctx: &MsaDistance<'_>, a: &ScoredRow, b: &ScoredRow) -> f64 {
    debug_assert_eq!(a.len, b.len);
    debug_assert!(a.len <= MAX_WIDTH);
    let (mut ca, mut cb) = (0, 0);
    let (mut ia, mut ib) = (0usize, 0usize);
    let (mut total, mut runs) = (0i64, 0i64);
    for (&x, &y) in a.presence.iter().zip(b.presence.iter()) {
        runs += ends(x, y, &mut ca) + ends(y, x, &mut cb);
        let mut common = x & y;
        while common != 0 {
            // Bits strictly before the next shared position.
            let prefix = (common & common.wrapping_neg()) - 1;
            let u = a.code[ia + (x & prefix).count_ones() as usize] as usize;
            let v = b.code[ib + (y & prefix).count_ones() as usize] as usize;
            if u < ctx.nalpha && v < ctx.nalpha {
                total += ctx.flat[u * ctx.nalpha + v] as i64;
            }
            common &= common - 1;
        }
        ia += x.count_ones() as usize;
        ib += y.count_ones() as usize;
    }
    // A gap block may extend through the last real column and padding.
    runs += (ca + cb) as i64;
    (total + runs * ctx.penalty as i64) as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{naive_pair_score, scoring_matrix_distance};

    fn check(ctx: &MsaDistance<'_>, a: &[u8], b: &[u8]) -> bool {
        let x = ctx.row(a);
        let y = ctx.row(b);
        let bits = a.len() == b.len() && !x.presence.is_empty() && !y.presence.is_empty();
        if bits {
            // Compare before normalization so neither clamping nor a zero
            // denominator can conceal a gap-count or substitution error.
            let expected = naive_pair_score(a, b, ctx.matrix, ctx.amino_map, ctx.penalty);
            assert_eq!(score(ctx, &x, &y).to_bits(), expected.to_bits());
        }
        let expected = scoring_matrix_distance(a, b, ctx.matrix, ctx.amino_map, ctx.penalty);
        assert_eq!(ctx.distance(&x, &y).to_bits(), expected.to_bits());
        bits
    }

    #[test]
    fn bits_exhaustive_gap_pairs_across_word_boundary() {
        let matrix = [vec![5]];
        let map = [0; 256];
        let mut ctx = MsaDistance::new(&matrix, &map, -7).unwrap();
        ctx.use_bits = true;
        // Every pair of 7-column occupancy masks, crossing bit 63 and
        // terminating in the last or the penultimate word of a gap run.
        for pair in 0u32..1 << 14 {
            let mut a = [b'A'; 67];
            let mut b = a;
            for k in 0..7 {
                if pair & (1 << k) == 0 { a[60 + k] = b'-'; }
                if pair & (1 << (7 + k)) == 0 { b[60 + k] = b'-'; }
            }
            assert!(check(&ctx, &a, &b));
        }
    }

    #[test]
    fn bits_long_double_gaps_and_asymmetric_scores() {
        let matrix = [vec![9, i32::MIN], vec![i32::MAX, 7]];
        let mut map = [255; 256];
        map[b'A' as usize] = 0;
        map[b'B' as usize] = 1;
        let mut seed = 0x86b3ac79u32;
        for penalty in [i32::MIN, -1530, 0, 9, i32::MAX] {
            let mut ctx = MsaDistance::new(&matrix, &map, penalty).unwrap();
            ctx.use_bits = true;
            for len in [64, 65, 127, 128, 129, 256, 511, 1024] {
                for _ in 0..32 {
                    let mut row = || -> Vec<u8> {
                        (0..len).map(|k| {
                            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                            if len >= 256 && (64..192).contains(&k) {
                                b'-'
                            } else {
                                b"AAABBX--"[(seed >> 29) as usize]
                            }
                        }).collect()
                    };
                    let a = row();
                    let b = row();
                    assert!(check(&ctx, &a, &b));
                    assert!(check(&ctx, &b, &a));
                }
            }
        }
    }

    #[test]
    fn bits_sparse_short_and_unequal_width_fallbacks() {
        let matrix = [vec![5]];
        let map = [0; 256];
        let mut ctx = MsaDistance::new(&matrix, &map, -3).unwrap();
        ctx.use_bits = true;
        assert!(prepare(MAX_WIDTH + 1, &[]).is_empty());
        assert!(!check(&ctx, &[b'A'; 63], &[b'A'; 63]));
        assert!(!check(&ctx, &[b'A'; 128], &[b'A'; 127]));
        let mut sparse = [b'-'; 1024];
        sparse[511] = b'A';
        assert!(!check(&ctx, &sparse, &[b'A'; 1024]));
        assert!(!check(&ctx, &[b'-'; 64], &[b'A'; 64]));
        ctx.use_bits = false;
        assert!(!check(&ctx, &[b'A'; 128], &[b'A'; 128]));
    }
}
