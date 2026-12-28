//! Test-only bridge to the in-tree PDB reader and native FMA 3Di encoder.
use foldseek_fast::structure::{read_structure_file, ParseOpts};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::fs::File;

fn main() {
    let a: Vec<_> = std::env::args_os().skip(1).collect();
    assert!(a.len() >= 3);
    let mut aa = BufWriter::new(File::create_new(&a[0]).unwrap());
    let mut ss = BufWriter::new(File::create_new(&a[1]).unwrap());
    for path in &a[2..] {
        let chains = read_structure_file(Path::new(path), ParseOpts::default()).unwrap();
        assert!(!chains.is_empty(), "no chains in {path:?}");
        for ch in chains {
            for (file, seq) in [(&mut aa, ch.aa), (&mut ss, ch.ss)] {
                writeln!(file, ">{}", ch.name).unwrap();
                file.write_all(&seq).unwrap();
                file.write_all(b"\n").unwrap();
            }
        }
    }
    aa.flush().unwrap();
    ss.flush().unwrap();
}
