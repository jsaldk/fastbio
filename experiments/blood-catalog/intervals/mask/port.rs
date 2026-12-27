include!("../io.rs");

const ARGS: [&str; 9] = ["--program", "convert2blastmask", "-masking_algorithm", "dust", "-masking_options", "default", "-outfmt", "interval", "-in"];

fn emit(out: &mut Vec<u8>, first: usize, pos: usize) {
    writeln!(out, "{} - {}", first, pos-1).unwrap();
}

fn convert(data: &[u8]) -> Option<Vec<u8>> {
    let n = data.len();
    let mut out = Vec::with_capacity(n/32);
    let mut i = 0;
    while i < n {
        if data[i] != b'>' { return None; }
        let header = data[i..].iter().position(|&c| c == b'\n')?;
        if header < 2 { return None; }
        i += header+1;
        let (mut pos, mut first) = (0, n);
        while i < n && data[i] != b'>' {
            match data[i] {
                b'\n' => { i += 1; continue; }
                b'a'..=b'z' => { if first == n { first = pos; } }
                b'A'..=b'Z' => {
                    if first != n {
                        emit(&mut out, first, pos);
                        first = n;
                    }
                }
                _ => return None,
            }
            pos += 1;
            i += 1;
        }
        if pos == 0 || (i < n && data[i-1] != b'\n') { return None; }
        if first != n { emit(&mut out, first, pos); }
    }
    Some(out)
}
