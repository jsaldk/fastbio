//! Deterministic synthetic multi-species proteome and all-vs-all hit generator
//! for testing and reproducible benchmarking.

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

const AA: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Generate `n_species` proteomes with `n_families` planted orthogroups (including
/// conserved single-copy families, duplications, and unique genes) plus an exact
/// corresponding `outfmt 6` BLAST hit file.
pub fn generate_synthetic_dataset(
    out_dir: &Path,
    n_species: usize,
    n_families: usize,
    noise_rate: f64,
    seed: u64,
) -> io::Result<()> {
    let proteomes_dir = out_dir.join("proteomes");
    fs::create_dir_all(&proteomes_dir)?;
    let mut rng = SplitMix64(seed);

    let mut families: Vec<Vec<(usize, String, usize)>> = vec![Vec::new(); n_families];
    let mut sp_writers: Vec<BufWriter<File>> = Vec::with_capacity(n_species);
    for sp in 0..n_species {
        let p = proteomes_dir.join(format!("species_{sp:02}.faa"));
        sp_writers.push(BufWriter::new(File::create(p)?));
    }

    for (fam, members) in families.iter_mut().enumerate() {
        let base_len = 150 + (rng.next_u64() as usize % 350);
        let mut template = Vec::with_capacity(base_len);
        for _ in 0..base_len {
            template.push(AA[rng.next_u64() as usize % AA.len()]);
        }
        let is_single_copy = fam % 3 != 2;
        for (sp, w) in sp_writers.iter_mut().enumerate() {
            let copies = if is_single_copy {
                1
            } else {
                1 + (rng.next_u64() as usize % 2)
            };
            for copy in 0..copies {
                let id = format!("sp{sp:02}_fam{fam:04}_c{copy}");
                let mut seq = template.clone();
                let mut_count = (seq.len() / 12).max(1);
                for _ in 0..mut_count {
                    let pos = rng.next_u64() as usize % seq.len();
                    seq[pos] = AA[rng.next_u64() as usize % AA.len()];
                }
                writeln!(w, ">{id}")?;
                writeln!(w, "{}", std::str::from_utf8(&seq).expect("ascii aa"))?;
                members.push((sp, id, seq.len()));
            }
        }
    }

    // Add one unassigned orphan gene per species.
    let mut all_genes: Vec<(usize, String, usize)> = Vec::new();
    for (sp, w) in sp_writers.iter_mut().enumerate() {
        let id = format!("sp{sp:02}_orphan_0");
        let len = 120 + (rng.next_u64() as usize % 80);
        let mut seq = Vec::with_capacity(len);
        for _ in 0..len {
            seq.push(AA[rng.next_u64() as usize % AA.len()]);
        }
        writeln!(w, ">{id}")?;
        writeln!(w, "{}", std::str::from_utf8(&seq).expect("ascii aa"))?;
        all_genes.push((sp, id, len));
        w.flush()?;
    }

    for members in &families {
        for g in members {
            all_genes.push(g.clone());
        }
    }

    let mut hit_w = BufWriter::new(File::create(out_dir.join("blast_hits.tsv"))?);
    for members in &families {
        for (i, (_, qid, qlen)) in members.iter().enumerate() {
            for (j, (_, tid, tlen)) in members.iter().enumerate() {
                if i == j {
                    continue;
                }
                let jitter = 0.85 + 0.30 * rng.next_f64();
                let bitscore = (1.15 * (*qlen.min(tlen) as f64) * jitter).max(40.0);
                writeln!(
                    hit_w,
                    "{qid}\t{tid}\t78.0\t{}\t20\t0\t1\t{qlen}\t1\t{tlen}\t1.0e-50\t{bitscore:.2}",
                    qlen.min(tlen)
                )?;
            }
        }
    }

    // Sparse low-score spurious inter-family noise edges to stress RBH cutoff filtering.
    let n_noise = ((all_genes.len() as f64) * noise_rate).round() as usize;
    for _ in 0..n_noise {
        let qi = rng.next_u64() as usize % all_genes.len();
        let ti = rng.next_u64() as usize % all_genes.len();
        if qi == ti {
            continue;
        }
        let (_, ref qid, qlen) = all_genes[qi];
        let (_, ref tid, tlen) = all_genes[ti];
        let bitscore = 22.0 + 10.0 * rng.next_f64();
        writeln!(
            hit_w,
            "{qid}\t{tid}\t24.0\t60\t45\t0\t1\t{qlen}\t1\t{tlen}\t5.0e-4\t{bitscore:.2}",
        )?;
    }
    hit_w.flush()?;
    Ok(())
}
