//! Inverted 6-mer counts for all-pairs protein distance rows.
//! See https://github.com/yih0nk/fast-mafft/blob/main/CHANGES.md.
//! A posting stores a row ID and multiplicity. For each query word visit
//! only later rows containing it, adding min(count_a, count_b) once.
//! The existing length correction and final division remain unchanged.
use super::{KtupleSeq, compute_lenfac};

pub struct ProteinPostings<'a> {
    seqs: &'a [KtupleSeq],
    words: Vec<Vec<(u32, u32)>>,
    lists: Vec<Vec<(u32, u32)>>,
}

impl<'a> ProteinPostings<'a> {
    /// Reject mixed alphabets, non-six-mers and oversized indices.
    pub fn new(seqs: &'a [KtupleSeq]) -> Option<Self> {
        if seqs.len() > u32::MAX as usize || seqs.iter().any(|s| s.dna || s.k != 6
            || s.points.as_ref().is_some_and(|p| p.len() > u32::MAX as usize)) {
            return None;
        }
        let mut lists = vec![Vec::new(); 46656];
        let mut words = Vec::with_capacity(seqs.len());
        let mut counts = vec![0u32; 46656];
        for (i, seq) in seqs.iter().enumerate() {
            let mut row = Vec::new();
            for &w in seq.points.as_deref().unwrap_or_default() {
                let v = &mut counts[w as usize];
                if *v == 0 { row.push((w, 0)); }
                *v += 1;
            }
            for (w, c) in &mut row {
                *c = std::mem::take(&mut counts[*w as usize]);
                lists[*w as usize].push((i as u32, *c));
            }
            words.push(row);
        }
        Some(Self { seqs, words, lists })
    }

    pub fn fill_row(&self, i: usize, out: &mut [f64], scratch: &mut Vec<u32>) {
        let a = &self.seqs[i];
        let tail = &self.seqs[i + 1..];
        debug_assert_eq!(out.len(), tail.len());
        let Some(p1) = &a.points else {
            out.fill(2.0);
            return;
        };
        scratch.clear();
        scratch.resize(tail.len(), 0);
        for &(w, multiplicity) in &self.words[i] {
            let list = &self.lists[w as usize];
            let split = list.partition_point(|&(j, _)| j as usize <= i);
            for &(j, count) in &list[split..] {
                // A total cannot exceed the smaller point-vector length.
                scratch[j as usize - i - 1] += multiplicity.min(count);
            }
        }
        for ((slot, b), &common) in out.iter_mut().zip(tail.iter()).zip(scratch.iter()) {
            let Some(p2) = &b.points else {
                *slot = 2.0;
                continue;
            };
            let denom = p1.len().min(p2.len());
            if denom == 0 {
                *slot = 2.0;
                continue;
            }
            let factor = compute_lenfac(a.nogap as f64, b.nogap as f64, 0.01, 10000.0, 10000.0, 0.1);
            *slot = (1.0 - common as f64 / denom as f64) * factor * 2.0;
        }
    }

    pub fn distances_from(&self, i: usize, scratch: &mut Vec<u32>) -> Vec<f64> {
        let mut out = vec![0.0f64; self.seqs.len() - i - 1];
        self.fill_row(i, &mut out, scratch);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{ktuple_distances_from, KtupleScratch};

    #[test]
    fn postings_compare_every_distance_bit() {
        let mut seqs: Vec<_> = [0, 1, 5, 6, 7, 25, 300, 2048].into_iter()
            .map(|len| KtupleSeq::new(&vec![b'A'; len], 6, false)).collect();
        let alphabet = b"ACDEFGHIKLMNPQRSTVWY-Xx.*a";
        let mut seed = 23u32;
        for i in 0..211 {
            let s: Vec<_> = (0..i*2).map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                alphabet[seed as usize % alphabet.len()]
            }).collect();
            seqs.push(KtupleSeq::new(&s, 6, false));
        }
        let index = ProteinPostings::new(&seqs).unwrap();
        let mut scratch = vec![99; 400];
        let mut base = KtupleScratch::default();
        for i in (0..seqs.len()).rev() {
            let a = ktuple_distances_from(&seqs, i, &mut base);
            let b = index.distances_from(i, &mut scratch);
            assert_eq!(a.len(), b.len());
            for (x,y) in a.iter().zip(b) { assert_eq!(x.to_bits(), y.to_bits()); }
        }
        assert!(ProteinPostings::new(&[KtupleSeq::new(b"ACGTACGT", 6, true)]).is_none());
        assert!(ProteinPostings::new(&[KtupleSeq::new(b"ACGTACGT", 5, false)]).is_none());
    }
}
