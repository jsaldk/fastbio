#[inline]
pub fn push_u64(out: &mut Vec<u8>, mut v: u64) {
    const PAIRS: &[u8; 200] = b"00010203040506070809101112131415161718192021222324252627282930313233343536373839404142434445464748495051525354555657585960616263646566676869707172737475767778798081828384858687888990919293949596979899";
    let mut tmp = [0u8; 20];
    let mut i = 20;
    while v >= 100 {
        let start = (v % 100) as usize * 2;
        i -= 2;
        tmp[i..i+2].copy_from_slice(&PAIRS[start..start+2]);
        v /= 100;
    }
    if v < 10 {
        i -= 1;
        tmp[i] = b'0' + v as u8;
    } else {
        let start = (v as usize) * 2;
        i -= 2;
        tmp[i..i+2].copy_from_slice(&PAIRS[start..start+2]);
    }
    out.extend_from_slice(&tmp[i..]);
}
