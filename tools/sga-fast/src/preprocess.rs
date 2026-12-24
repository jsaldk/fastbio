use crate::seqio::{self, SeqRecord};
use crate::simd;
use std::io::Write;

pub struct PreprocessOpts {
    pub inputs: Vec<String>,
    pub out: Option<String>,
    pub pe_mode: u32,
    pub pe_orphans: Option<String>,
    pub phred64: bool,
    pub quality_trim: i32,
    pub quality_filter: Option<usize>,
    pub min_length: usize,
    pub hard_clip: Option<usize>,
    pub permute_ambiguous: bool,
    pub sample: Option<f64>,
    pub dust: bool,
    pub dust_threshold: f64,
    pub suffix: Option<String>,
    pub verbose: bool,
}

impl Default for PreprocessOpts {
    fn default() -> Self {
        Self {
            inputs: Vec::new(),
            out: None,
            pe_mode: 0,
            pe_orphans: None,
            phred64: false,
            quality_trim: 0,
            quality_filter: None,
            min_length: 40,
            hard_clip: None,
            permute_ambiguous: false,
            sample: None,
            dust: false,
            dust_threshold: 4.0,
            suffix: None,
            verbose: false,
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }
}

fn process_one(rec: &mut SeqRecord, opts: &PreprocessOpts, rng: &mut Rng) -> bool {
    if opts.phred64 {
        if let Some(ref mut q) = rec.qual {
            for b in q.iter_mut() {
                *b = b.saturating_sub(31);
            }
        }
    }

    if let Some(hc) = opts.hard_clip {
        if rec.seq.len() > hc {
            rec.seq.truncate(hc);
            if let Some(ref mut q) = rec.qual {
                if q.len() > hc {
                    q.truncate(hc);
                }
            }
        }
    }

    // Heng Li's BWA quality trimming algorithm
    if opts.quality_trim > 0 {
        if let Some(ref mut q) = rec.qual {
            let l = q.len();
            if l > 0 {
                let qcut = opts.quality_trim;
                let mut sum = 0i32;
                let mut max_sum = 0i32;
                let mut trim_pos = l;
                let mut x = l;
                while x > 0 {
                    x -= 1;
                    let phred = q[x].saturating_sub(33) as i32;
                    sum += qcut - phred;
                    if sum < 0 {
                        break;
                    }
                    if sum > max_sum {
                        max_sum = sum;
                        trim_pos = x;
                    }
                }
                if trim_pos < l {
                    rec.seq.truncate(trim_pos);
                    q.truncate(trim_pos);
                }
            }
        }
    }

    if rec.seq.len() < opts.min_length {
        return false;
    }

    if let Some(max_low) = opts.quality_filter {
        if let Some(ref q) = rec.qual {
            let n_low = simd::count_low_qual(q, 33 + 3);
            if n_low > max_low {
                return false;
            }
        }
    }

    let mut has_n = false;
    for b in rec.seq.iter_mut() {
        let u = *b & 0xDF;
        if u != b'A' && u != b'C' && u != b'G' && u != b'T' {
            if opts.permute_ambiguous {
                const ACGT: [u8; 4] = [b'A', b'C', b'G', b'T'];
                *b = ACGT[(rng.next_u64() & 3) as usize];
            } else {
                has_n = true;
                break;
            }
        } else {
            *b = u;
        }
    }
    if has_n {
        return false;
    }

    if opts.dust && seqio::dust_score(&rec.seq) > opts.dust_threshold {
        return false;
    }

    if let Some(ref suf) = opts.suffix {
        rec.id.extend_from_slice(suf.as_bytes());
    }
    true
}

pub fn run(opts: &PreprocessOpts) -> Result<(), String> {
    if opts.inputs.is_empty() {
        return Err("preprocess: no input read files provided".to_string());
    }
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut passed: Vec<SeqRecord> = Vec::new();
    let mut orphans: Vec<SeqRecord> = Vec::new();
    let mut total_in = 0usize;

    match opts.pe_mode {
        1 => {
            if opts.inputs.len() < 2 || opts.inputs.len() % 2 != 0 {
                return Err("preprocess: --pe-mode=1 requires pairs of input files".to_string());
            }
            for pair in opts.inputs.chunks(2) {
                let mut r1 = seqio::read_records(&pair[0])
                    .map_err(|e| format!("preprocess: failed reading {}: {}", pair[0], e))?;
                let mut r2 = seqio::read_records(&pair[1])
                    .map_err(|e| format!("preprocess: failed reading {}: {}", pair[1], e))?;
                let n = r1.len().min(r2.len());
                total_in += n * 2;
                for (a, b) in r1.drain(..n).zip(r2.drain(..n)) {
                    if let Some(prob) = opts.sample {
                        if rng.next_f64() > prob {
                            continue;
                        }
                    }
                    let mut a = a;
                    let mut b = b;
                    let ok1 = process_one(&mut a, opts, &mut rng);
                    let ok2 = process_one(&mut b, opts, &mut rng);
                    if ok1 && ok2 {
                        passed.push(a);
                        passed.push(b);
                    } else if opts.pe_orphans.is_some() {
                        if ok1 {
                            orphans.push(a);
                        } else if ok2 {
                            orphans.push(b);
                        }
                    }
                }
            }
        }
        2 => {
            for inp in &opts.inputs {
                let mut recs = seqio::read_records(inp)
                    .map_err(|e| format!("preprocess: failed reading {}: {}", inp, e))?;
                total_in += recs.len();
                let mut it = recs.drain(..);
                while let (Some(mut a), Some(mut b)) = (it.next(), it.next()) {
                    if let Some(prob) = opts.sample {
                        if rng.next_f64() > prob {
                            continue;
                        }
                    }
                    let ok1 = process_one(&mut a, opts, &mut rng);
                    let ok2 = process_one(&mut b, opts, &mut rng);
                    if ok1 && ok2 {
                        passed.push(a);
                        passed.push(b);
                    } else if opts.pe_orphans.is_some() {
                        if ok1 {
                            orphans.push(a);
                        } else if ok2 {
                            orphans.push(b);
                        }
                    }
                }
            }
        }
        _ => {
            for inp in &opts.inputs {
                let mut recs = seqio::read_records(inp)
                    .map_err(|e| format!("preprocess: failed reading {}: {}", inp, e))?;
                total_in += recs.len();
                for mut rec in recs.drain(..) {
                    if let Some(prob) = opts.sample {
                        if rng.next_f64() > prob {
                            continue;
                        }
                    }
                    if process_one(&mut rec, opts, &mut rng) {
                        passed.push(rec);
                    }
                }
            }
        }
    }

    let buf = seqio::format_records(&passed, false);
    if let Some(ref out_path) = opts.out {
        std::fs::write(out_path, &buf)
            .map_err(|e| format!("preprocess: failed writing {}: {}", out_path, e))?;
    } else {
        let stdout = std::io::stdout();
        let mut handle = stdout.lock();
        handle
            .write_all(&buf)
            .map_err(|e| format!("preprocess: failed writing stdout: {}", e))?;
    }

    if let Some(ref orph_path) = opts.pe_orphans {
        let obuf = seqio::format_records(&orphans, false);
        std::fs::write(orph_path, &obuf)
            .map_err(|e| format!("preprocess: failed writing orphans {}: {}", orph_path, e))?;
    }

    if opts.verbose {
        eprintln!(
            "preprocess: {} in, {} passed, {} orphans (simd={})",
            total_in,
            passed.len(),
            orphans.len(),
            simd::active_name()
        );
    }
    Ok(())
}
