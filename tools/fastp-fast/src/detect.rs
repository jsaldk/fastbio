use std::collections::HashMap;

/// Known Illumina/BGI/Nextera adapters matching fastp 0.23.1 auto-detection table.
pub const KNOWN_ADAPTERS: &[(&str, &str)] = &[
    ("AGATCGGAAGAGCACACGTCTGAACTCCAGTCA", "Illumina TruSeq Adapter Read 1"),
    ("AGATCGGAAGAGCGTCGTGTAGGGAAAGAGTGT", "Illumina TruSeq Adapter Read 2"),
    ("CTGTCTCTTATACACATCT", "Nextera Transposase Sequence"),
    ("AAGTCGGAGGCCAAGCGGTCTTAGGAAGACAA", "BGI/MGI Adapter Read 1"),
    ("AAGTCGGATCGTAGCCATGTCGTTCTGTGAGCCAAGGAGTTG", "BGI/MGI Adapter Read 2"),
    ("TGGAATTCTCGGGTGCCAAGG", "Illumina Small RNA 3' Adapter"),
];

/// Matches fastp 0.23.1 NextSeq/NovaSeq header prefix auto-detection for polyG trimming.
#[inline]
pub fn is_two_color_header(header: &[u8]) -> bool {
    let h = if header.first() == Some(&b'@') {
        &header[1..]
    } else {
        header
    };
    h.starts_with(b"NS")
        || h.starts_with(b"NB")
        || h.starts_with(b"A0")
        || h.starts_with(b"NDX")
}

/// Detect adapter sequence from a sample of reads (matching fastp 0.23.1 behavior).
/// Checks known adapters first via 12-mer hit counting and extends if needed.
pub fn detect_adapter_from_samples(samples: &[&[u8]]) -> Option<(String, String)> {
    let n = samples.len();
    if n < 1000 {
        return None;
    }

    // 1. Check known adapters by 12-bp seed hits (fast and high-precision)
    let mut best_known: Option<(usize, &str, &str)> = None;
    for &(seq, name) in KNOWN_ADAPTERS {
        let seed = &seq.as_bytes()[..seq.len().min(12)];
        let mut hits = 0usize;
        for &read in samples {
            if read.len() >= seed.len() && memmem_short(read, seed) {
                hits += 1;
            }
        }
        // fastp requires meaningful adapter prevalence (>= 1% and >= 50 hits)
        if hits >= 50 && hits * 100 >= n {
            if best_known.map_or(true, |(b, _, _)| hits > b) {
                best_known = Some((hits, seq, name));
            }
        }
    }
    if let Some((_, seq, name)) = best_known {
        return Some((seq.to_string(), name.to_string()));
    }

    // 2. Fallback de-novo 10-mer suffix detector (for non-standard adapters)
    let mut kmer_counts: HashMap<u32, u32> = HashMap::with_capacity(4096);
    for &read in samples {
        if read.len() < 20 {
            continue;
        }
        // Sample last 10-mer of read (where read-through adapters accumulate)
        if let Some(code) = encode_10mer(&read[read.len() - 10..]) {
            *kmer_counts.entry(code).or_insert(0) += 1;
        }
    }
    let (&top_kmer, &top_cnt) = kmer_counts.iter().max_by_key(|(_, &c)| c)?;
    if (top_cnt as usize) < 100 || (top_cnt as usize) * 100 < n * 2 {
        return None;
    }
    // Reject homopolymer / polyG / polyA 10-mers
    let kmer_str = decode_10mer(top_kmer);
    if is_low_complexity_10mer(kmer_str.as_bytes()) {
        return None;
    }
    Some((kmer_str, "Auto-detected adapter".to_string()))
}

#[inline]
fn memmem_short(hay: &[u8], needle: &[u8]) -> bool {
    let first = needle[0];
    let nlen = needle.len();
    let mut pos = 0;
    while pos + nlen <= hay.len() {
        match memchr::memchr(first, &hay[pos..hay.len() - nlen + 1]) {
            Some(off) => {
                let p = pos + off;
                if &hay[p..p + nlen] == needle {
                    return true;
                }
                pos = p + 1;
            }
            None => return false,
        }
    }
    false
}

#[inline]
fn encode_10mer(s: &[u8]) -> Option<u32> {
    let mut code = 0u32;
    for &b in s {
        let v = match b {
            b'A' | b'a' => 0u32,
            b'T' | b't' => 1u32,
            b'C' | b'c' => 2u32,
            b'G' | b'g' => 3u32,
            _ => return None,
        };
        code = (code << 2) | v;
    }
    Some(code)
}

fn decode_10mer(mut code: u32) -> String {
    const LUT: [u8; 4] = [b'A', b'T', b'C', b'G'];
    let mut out = [0u8; 10];
    for i in (0..10).rev() {
        out[i] = LUT[(code & 3) as usize];
        code >>= 2;
    }
    String::from_utf8(out.to_vec()).unwrap()
}

fn is_low_complexity_10mer(s: &[u8]) -> bool {
    let mut counts = [0u8; 4];
    for &b in s {
        match b {
            b'A' => counts[0] += 1,
            b'T' => counts[1] += 1,
            b'C' => counts[2] += 1,
            b'G' => counts[3] += 1,
            _ => {}
        }
    }
    counts.iter().any(|&c| c >= 8)
}
