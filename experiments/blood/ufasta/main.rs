use std::io::{self, Read, Write};
fn main() {
    let mut src = Vec::new();
    io::stdin().read_to_end(&mut src).unwrap();
    let mut out = Vec::with_capacity(src.len() / 8 * 21);
    let t0 = std::time::Instant::now();
    for x in src.chunks_exact(8) {
        push_u64(&mut out, u64::from_le_bytes(x.try_into().unwrap()));
        out.push(b'\n');
    }
    let elapsed = t0.elapsed().as_nanos();
    eprintln!("{}", elapsed);
    io::stdout().write_all(&out).unwrap();
}
