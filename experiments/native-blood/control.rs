use std::io::{self, Read, Write};
use std::time::Instant;

fn main() {
    let mut input = Vec::new();
    io::stdin().read_to_end(&mut input).unwrap();
    assert_eq!(input.len() % 8, 0);
    let mut out = Vec::with_capacity(input.len() / 8 * 21);
    let start = Instant::now();
    for word in input.chunks_exact(8) {
        let v = u64::from_le_bytes(word.try_into().unwrap());
        // CALL_HELPER
        out.push(b'\n');
    }
    eprintln!("{}", start.elapsed().as_nanos());
    io::stdout().write_all(&out).unwrap();
}
