//! Test-only adapter to the existing mafft-tree crate. Build as an example.
//! 'prepare' consumes the public unaligned protein FASTA and freezes the
//! first-pass distances outside timing. Default mode reads that same triangle.
use mafft_tree::{ClusterMethod, DistanceMatrix, KtupleScratch, KtupleSeq,
                 ktuple_distances_from, musclesupg};
use std::io::{self, BufRead, BufWriter, Read, Write};

fn main() -> io::Result<()> {
    let mut input = io::stdin().lock();
    let mut out = BufWriter::new(io::stdout().lock());
    if std::env::args().nth(1).as_deref() == Some("prepare") {
        let mut seqs: Vec<Vec<u8>> = Vec::new();
        for line in input.lines() {
            let line = line?;
            if line.starts_with('>') {
                seqs.push(Vec::new());
            } else if !line.trim().is_empty() {
                seqs.last_mut().expect("FASTA header").extend_from_slice(line.trim().as_bytes());
            }
        }
        assert!((2..=100_000).contains(&seqs.len()));
        let prepared: Vec<_> = seqs.iter().map(|s| KtupleSeq::new(s, 6, false)).collect();
        let mut scratch = KtupleScratch::default();
        out.write_all(&(seqs.len() as u64).to_le_bytes())?;
        for i in 0..seqs.len() {
            for d in ktuple_distances_from(&prepared, i, &mut scratch) {
                assert!((0.0..=10.0).contains(&d));
                out.write_all(&d.to_le_bytes())?;
            }
        }
        return out.flush();
    }
    let mut header = [0; 8];
    input.read_exact(&mut header)?;
    let n = u64::from_le_bytes(header) as usize;
    assert!((2..=100_000).contains(&n));
    let mut rows = Vec::with_capacity(n);
    let mut bytes = vec![0; 8*(n-1)];
    for size in (0..n).rev() {
        let row = &mut bytes[..size*8];
        input.read_exact(row)?;
        rows.push(row.chunks_exact(8).map(|p| f64::from_le_bytes(p.try_into().unwrap())).collect());
    }
    assert_eq!(input.read(&mut header)?, 0);
    let dm = DistanceMatrix::from_upper_rows(rows);
    let topo = musclesupg(&dm, ClusterMethod::default());
    assert_eq!(topo.steps.len(), n-1);
    for step in topo.steps {
        // The lower endpoint survives and remains the first member.
        out.write_all(&(step.left[0] as u64).to_le_bytes())?;
        out.write_all(&(step.right[0] as u64).to_le_bytes())?;
        out.write_all(&step.left_length.to_le_bytes())?;
        out.write_all(&step.right_length.to_le_bytes())?;
    }
    out.flush()
}
