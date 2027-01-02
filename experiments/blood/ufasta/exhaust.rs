include!("backport.rs");

fn main() {
    // All possible 8-digit blocks, including every leading-zero case.
    let mut out = Vec::with_capacity(20);
    for v in 0..100_000_000u32 {
        let block = decimal_block(v).to_le_bytes();
        let mut w = v;
        for &c in block.iter().rev() {
            assert_eq!(c, b'0' + (w % 10) as u8);
            w /= 10;
        }
        let start = block[..7].iter().take_while(|&&d| d == b'0').count();
        out.clear();
        push_u64(&mut out, u64::from(v));
        assert_eq!(&out, &block[start..]);
    }
    println!("Passed decimal_block and push_u64 for all 100000000 values 0..=99999999");
}
