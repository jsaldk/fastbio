// Fragment sequence bias correction (-b / --frag-bias-correct <genome.fa>).
// Clean-room positional PWM log-odds bias model inspired by Roberts et al. (2011).
// Learns observed nucleotide frequencies around mapped fragment 5' start sites
// versus the transcriptomic expected background, then computes per-transcript
// bias-adjusted effective lengths deterministically.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

use crate::gtf::RefTranscript;

pub const BIAS_UPSTREAM: isize = 8;
pub const BIAS_DOWNSTREAM: isize = 12;
pub const BIAS_WIN: usize = (BIAS_UPSTREAM + BIAS_DOWNSTREAM + 1) as usize; // 21
const PSEUDOCOUNT: f64 = 1.0;
const MIN_OBS_FRAGS: f64 = 64.0;
const MAX_POS_LOG_RATIO: f64 = 1.0;
const MIN_TX_BIAS_FACTOR: f64 = 0.25;
const MAX_TX_BIAS_FACTOR: f64 = 4.0;
// Damping factor preventing correlated positions across the 21-bp window from
// double-counting joint GC/base composition (matching effective k-mer degrees of freedom).
const SCORE_DAMP: f64 = 0.35;

#[inline]
pub fn base_code(b: u8) -> Option<usize> {
    match b {
        b'A' | b'a' => Some(0),
        b'C' | b'c' => Some(1),
        b'G' | b'g' => Some(2),
        b'T' | b't' => Some(3),
        _ => None,
    }
}

#[inline]
fn comp_code(code: usize) -> usize {
    3 - code
}

pub struct GenomeFasta {
    chroms: HashMap<String, Vec<u8>>,
}

impl GenomeFasta {
    pub fn load(path: &Path) -> io::Result<Self> {
        let f = File::open(path)?;
        let mut reader = BufReader::with_capacity(256 * 1024, f);
        let mut buf = Vec::with_capacity(512);
        let mut chroms: HashMap<String, Vec<u8>> = HashMap::new();
        let mut cur_name: Option<String> = None;
        let mut cur_seq: Vec<u8> = Vec::new();

        loop {
            buf.clear();
            if reader.read_until(b'\n', &mut buf)? == 0 {
                break;
            }
            while matches!(buf.last(), Some(b'\n' | b'\r')) {
                buf.pop();
            }
            if buf.is_empty() {
                continue;
            }
            if buf[0] == b'>' {
                if let Some(name) = cur_name.take() {
                    chroms.insert(name, std::mem::take(&mut cur_seq));
                }
                let header = &buf[1..];
                let end = header
                    .iter()
                    .position(|&b| b == b' ' || b == b'\t')
                    .unwrap_or(header.len());
                cur_name = Some(String::from_utf8_lossy(&header[..end]).into_owned());
            } else if cur_name.is_some() {
                cur_seq.reserve(buf.len());
                for &b in &buf {
                    if !b.is_ascii_whitespace() {
                        cur_seq.push(b.to_ascii_uppercase());
                    }
                }
            }
        }
        if let Some(name) = cur_name.take() {
            chroms.insert(name, cur_seq);
        }
        Ok(Self { chroms })
    }

    #[inline]
    pub fn chrom_seq(&self, name: &str) -> Option<&[u8]> {
        self.chroms.get(name).map(|v| v.as_slice())
    }

    /// Extracts spliced transcript sequence in 5' -> 3' orientation (reverse-complemented
    /// when `tx.strand == '-'`). Returns `None` if chromosome is absent from FASTA.
    pub fn transcript_seq(&self, tx: &RefTranscript) -> Option<Vec<u8>> {
        let chrom = self.chrom_seq(&tx.chrom)?;
        let total = tx.length() as usize;
        let mut out = Vec::with_capacity(total);
        for &(s, e) in &tx.exons {
            let su = s as usize;
            let eu = e as usize;
            if su >= chrom.len() {
                out.resize(out.len() + eu.saturating_sub(su), b'N');
                continue;
            }
            let end_clamped = eu.min(chrom.len());
            out.extend_from_slice(&chrom[su..end_clamped]);
            if eu > end_clamped {
                out.resize(out.len() + (eu - end_clamped), b'N');
            }
        }
        if tx.strand == '-' {
            out.reverse();
            for b in &mut out {
                *b = match *b {
                    b'A' => b'T',
                    b'T' => b'A',
                    b'C' => b'G',
                    b'G' => b'C',
                    _ => b'N',
                };
            }
        }
        Some(out)
    }
}

/// Positional PWM log-odds bias model around fragment 5' start positions.
pub struct FragBiasModel {
    pub obs: [[f64; 4]; BIAS_WIN],
    pub exp: [[f64; 4]; BIAS_WIN],
    pub log_ratio: [[f64; 4]; BIAS_WIN],
    pub total_obs: f64,
    pub active: bool,
}

impl FragBiasModel {
    pub fn new() -> Self {
        Self {
            obs: [[0.0; 4]; BIAS_WIN],
            exp: [[0.0; 4]; BIAS_WIN],
            log_ratio: [[0.0; 4]; BIAS_WIN],
            total_obs: 0.0,
            active: false,
        }
    }

    /// Accumulate observed genomic window around a fragment's 5' start coordinate.
    /// `pos_0b` is the 0-based genomic start for `+` strand (or exclusive end for `-`).
    #[inline]
    pub fn add_observed_genomic(&mut self, chrom: &[u8], pos_0b: u32, is_minus: bool, weight: f64) {
        if weight <= 0.0 || chrom.is_empty() {
            return;
        }
        let len = chrom.len() as isize;
        let anchor = pos_0b as isize;
        if is_minus {
            let p = anchor - 1;
            if p < 0 || p >= len {
                return;
            }
            for w in 0..BIAS_WIN {
                let off = w as isize - BIAS_UPSTREAM;
                let idx = p - off;
                if idx >= 0 && idx < len {
                    if let Some(c) = base_code(chrom[idx as usize]) {
                        self.obs[w][comp_code(c)] += weight;
                    }
                }
            }
        } else {
            if anchor < 0 || anchor >= len {
                return;
            }
            for w in 0..BIAS_WIN {
                let off = w as isize - BIAS_UPSTREAM;
                let idx = anchor + off;
                if idx >= 0 && idx < len {
                    if let Some(c) = base_code(chrom[idx as usize]) {
                        self.obs[w][c] += weight;
                    }
                }
            }
        }
        self.total_obs += weight;
    }

    /// Accumulate expected background nucleotide counts across a spliced transcript.
    /// Strided sampling bounds cost on very long transcripts while remaining deterministic.
    pub fn add_expected_transcript(&mut self, tx_seq: &[u8], weight: f64) {
        let len = tx_seq.len();
        if weight <= 0.0 || len < BIAS_WIN {
            return;
        }
        let max_positions = 512usize;
        let usable = len - BIAS_WIN + 1;
        let step = (usable / max_positions).max(1);
        let pos_weight = weight * (step as f64);

        let mut start = 0usize;
        while start < usable {
            let win = &tx_seq[start..start + BIAS_WIN];
            for w in 0..BIAS_WIN {
                if let Some(c) = base_code(win[w]) {
                    self.exp[w][c] += pos_weight;
                }
            }
            start += step;
        }
    }

    /// Finalize smoothed log-odds matrix `ln(P_obs[w][b] / P_exp[w][b])`.
    pub fn finalize(&mut self) {
        if self.total_obs < MIN_OBS_FRAGS {
            self.active = false;
            return;
        }
        let mut any_exp = false;
        for w in 0..BIAS_WIN {
            let ot: f64 = self.obs[w].iter().sum::<f64>() + 4.0 * PSEUDOCOUNT;
            let et: f64 = self.exp[w].iter().sum::<f64>() + 4.0 * PSEUDOCOUNT;
            if et > 4.0 * PSEUDOCOUNT {
                any_exp = true;
            }
            for b in 0..4 {
                let po = (self.obs[w][b] + PSEUDOCOUNT) / ot;
                let pe = (self.exp[w][b] + PSEUDOCOUNT) / et;
                let lr = (po / pe).ln().clamp(-MAX_POS_LOG_RATIO, MAX_POS_LOG_RATIO);
                self.log_ratio[w][b] = lr;
            }
        }
        self.active = any_exp;
    }

    /// Compute the multiplicative bias factor for a transcript effective length.
    /// Returns 1.0 when model is inactive or transcript is too short.
    pub fn transcript_bias_factor(&self, tx_seq: &[u8]) -> f64 {
        if !self.active || tx_seq.len() < BIAS_WIN {
            return 1.0;
        }
        let usable = tx_seq.len() - BIAS_WIN + 1;
        let step = (usable / 1024).max(1);
        let mut sum_w = 0.0_f64;
        let mut n_pos = 0u64;

        let mut start = 0usize;
        while start < usable {
            let win = &tx_seq[start..start + BIAS_WIN];
            let mut score = 0.0_f64;
            for w in 0..BIAS_WIN {
                if let Some(c) = base_code(win[w]) {
                    score += self.log_ratio[w][c];
                }
            }
            sum_w += (score * SCORE_DAMP).clamp(-1.5, 1.5).exp();
            n_pos += 1;
            start += step;
        }
        if n_pos == 0 {
            1.0
        } else {
            (sum_w / n_pos as f64).clamp(MIN_TX_BIAS_FACTOR, MAX_TX_BIAS_FACTOR)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bias_neutral_sequence() {
        let chrom = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT".to_vec();
        let mut m = FragBiasModel::new();
        for i in 0..100 {
            let pos = (8 + (i % 32)) as u32;
            m.add_observed_genomic(&chrom, pos, false, 1.0);
        }
        m.add_expected_transcript(&chrom, 100.0);
        m.finalize();
        assert!(m.active);
        let f = m.transcript_bias_factor(&chrom);
        assert!((f - 1.0).abs() < 0.25, "expected near-neutral bias factor, got {f}");
    }

    #[test]
    fn test_bias_gc_enrichment() {
        let gc_rich = b"GCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGC";
        let at_rich = b"ATATATATATATATATATATATATATATATATATATATATATATATATATATATATATATATAT";
        let mut m = FragBiasModel::new();
        for _ in 0..200 {
            m.add_observed_genomic(gc_rich, 20, false, 1.0);
        }
        m.add_expected_transcript(gc_rich, 100.0);
        m.add_expected_transcript(at_rich, 100.0);
        m.finalize();
        assert!(m.active);
        let f_gc = m.transcript_bias_factor(gc_rich);
        let f_at = m.transcript_bias_factor(at_rich);
        assert!(f_gc > f_at * 2.0, "expected GC factor ({f_gc}) >> AT factor ({f_at})");
    }
}
