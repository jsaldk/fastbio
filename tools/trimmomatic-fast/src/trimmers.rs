use crate::illuminaclip::{IlluminaClipper, IlluminaScratch};
use crate::simd;
use std::io;

const MAXINFO_LONGEST_READ: usize = 1000;

#[derive(Clone, Debug)]
pub struct MaxInfoTable {
    length_score: Vec<i64>,
    qual_prob: [i64; 61],
    par_length: i32,
    strictness: f32,
    norm: f64,
}

impl MaxInfoTable {
    pub fn new(par_length: i32, strictness: f32) -> Self {
        let mut length_tmp = vec![0.0f64; MAXINFO_LONGEST_READ];
        for (i, slot) in length_tmp.iter_mut().enumerate() {
            let e = ((par_length - (i as i32) - 1) as f64).exp();
            let l1 = (1.0f64 / (1.0f64 + e)).ln();
            let l2 = ((i + 1) as f64).ln() * ((1.0f32 - strictness) as f64);
            *slot = l1 + l2;
        }

        let mut qual_tmp = [0.0f64; 61];
        for (i, slot) in qual_tmp.iter_mut().enumerate() {
            let p_err = 0.1f64.powf((0.5f64 + (i as f64)) / 10.0f64);
            *slot = (1.0f64 - p_err).ln() * (strictness as f64);
        }

        let norm = calc_normalization(&length_tmp, 2000).max(calc_normalization(&qual_tmp, 2000));
        let length_score: Vec<i64> = length_tmp.iter().map(|&v| java_d2l(v * norm)).collect();
        let mut qual_prob = [0i64; 61];
        for i in 0..61 {
            qual_prob[i] = java_d2l(qual_tmp[i] * norm);
        }

        Self {
            length_score,
            qual_prob,
            par_length,
            strictness,
            norm,
        }
    }

    #[inline]
    fn length_score_at(&self, i: usize) -> i64 {
        if i < self.length_score.len() {
            self.length_score[i]
        } else {
            let e = ((self.par_length - (i as i32) - 1) as f64).exp();
            let l1 = (1.0f64 / (1.0f64 + e)).ln();
            let l2 = ((i + 1) as f64).ln() * ((1.0f32 - self.strictness) as f64);
            java_d2l((l1 + l2) * self.norm)
        }
    }

    #[inline]
    fn qual_prob_at(&self, q: i16) -> i64 {
        let idx = q.clamp(0, 60) as usize;
        self.qual_prob[idx]
    }
}

/// Exact Trimmomatic v0.32 `calcNormalization`: starts with `max = arr[0]` (no abs on index 0!).
fn calc_normalization(arr: &[f64], factor: i32) -> f64 {
    let mut max = arr[0];
    for &v in &arr[1..] {
        let a = v.abs();
        if a > max {
            max = a;
        }
    }
    9.223372036854776e18f64 / (max * (factor as f64))
}

#[inline]
fn java_d2l(v: f64) -> i64 {
    if v.is_nan() {
        0
    } else if v >= (i64::MAX as f64) {
        i64::MAX
    } else if v <= (i64::MIN as f64) {
        i64::MIN
    } else {
        v as i64
    }
}

#[derive(Clone, Debug)]
pub enum Trimmer {
    IlluminaClip(IlluminaClipper),
    SlidingWindow {
        window_length: i32,
        required_quality: f32,
    },
    Leading {
        qual: i32,
    },
    Trailing {
        qual: i32,
    },
    Crop {
        len: usize,
    },
    HeadCrop {
        pos: usize,
    },
    MinLen {
        min_len: usize,
    },
    AvgQual {
        qual: i32,
    },
    MaxInfo(MaxInfoTable),
    ToPhred33,
    ToPhred64,
}

impl Trimmer {
    pub fn parse(spec: &str) -> io::Result<Self> {
        let (name, args) = match spec.find(':') {
            Some(idx) if idx > 0 => (&spec[..idx], &spec[idx + 1..]),
            _ => (spec, ""),
        };

        match name {
            "ILLUMINACLIP" => Ok(Trimmer::IlluminaClip(IlluminaClipper::from_args(args)?)),
            "LEADING" => Ok(Trimmer::Leading {
                qual: parse_i32(args, spec)?,
            }),
            "TRAILING" => Ok(Trimmer::Trailing {
                qual: parse_i32(args, spec)?,
            }),
            "HEADCROP" => Ok(Trimmer::HeadCrop {
                pos: parse_i32(args, spec)?.max(0) as usize,
            }),
            "CROP" => Ok(Trimmer::Crop {
                len: parse_i32(args, spec)?.max(0) as usize,
            }),
            "SLIDINGWINDOW" => {
                let parts: Vec<&str> = args.split(':').collect();
                if parts.len() < 2 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("Invalid SLIDINGWINDOW: {}", spec),
                    ));
                }
                let window_length = parse_i32(parts[0], spec)?;
                let required_quality = parse_f32(parts[1], spec)?;
                Ok(Trimmer::SlidingWindow {
                    window_length,
                    required_quality,
                })
            }
            "MAXINFO" => {
                let parts: Vec<&str> = args.split(':').collect();
                if parts.len() < 2 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("Invalid MAXINFO: {}", spec),
                    ));
                }
                let par_length = parse_i32(parts[0], spec)?;
                let strictness = parse_f32(parts[1], spec)?;
                Ok(Trimmer::MaxInfo(MaxInfoTable::new(par_length, strictness)))
            }
            "MINLEN" => Ok(Trimmer::MinLen {
                min_len: parse_i32(args, spec)?.max(0) as usize,
            }),
            "AVGQUAL" => Ok(Trimmer::AvgQual {
                qual: parse_i32(args, spec)?,
            }),
            "TOPHRED33" => Ok(Trimmer::ToPhred33),
            "TOPHRED64" => Ok(Trimmer::ToPhred64),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Unknown trimmer: {}", name),
            )),
        }
    }
}

fn parse_i32(s: &str, ctx: &str) -> io::Result<i32> {
    s.parse::<i32>().map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Invalid integer '{}' in {}", s, ctx),
        )
    })
}

fn parse_f32(s: &str, ctx: &str) -> io::Result<f32> {
    s.parse::<f32>().map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Invalid float '{}' in {}", s, ctx),
        )
    })
}

/// Zero-copy mutable view of a single read during trimming.
/// Only uses `qual_override` when `TOPHRED33` or `TOPHRED64` changes the quality bytes.
#[derive(Clone, Copy, Debug)]
pub struct ReadView {
    pub alive: bool,
    pub start: usize,
    pub end: usize,
    pub head_pos: usize,
    pub phred_offset: i32,
    pub qual_overridden: bool,
}

impl ReadView {
    #[inline]
    pub fn new(len: usize, phred_offset: i32) -> Self {
        Self {
            alive: true,
            start: 0,
            end: len,
            head_pos: 0,
            phred_offset,
            qual_overridden: false,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.end - self.start
    }

    #[inline]
    pub fn slice<'a>(&self, raw: &'a [u8]) -> &'a [u8] {
        &raw[self.start..self.end]
    }

    #[inline]
    pub fn qual_slice<'a>(&self, raw_qual: &'a [u8], qual_override: &'a [u8]) -> &'a [u8] {
        if self.qual_overridden {
            &qual_override[self.start..self.end]
        } else {
            &raw_qual[self.start..self.end]
        }
    }

    #[inline]
    pub fn trim_sub(&mut self, rel_start: usize, mut rel_len: usize) {
        let cur_len = self.end - self.start;
        if rel_start + rel_len > cur_len {
            rel_len = cur_len.saturating_sub(rel_start);
        }
        self.start += rel_start;
        self.end = self.start + rel_len;
        self.head_pos += rel_start;
    }
}

pub struct WorkerScratch {
    pub illumina: IlluminaScratch,
    pub eff_qual: Vec<i16>,
    pub qual_buf1: Vec<u8>,
    pub qual_buf2: Vec<u8>,
}

impl WorkerScratch {
    pub fn new() -> Self {
        Self {
            illumina: IlluminaScratch::new(),
            eff_qual: Vec::with_capacity(512),
            qual_buf1: Vec::with_capacity(512),
            qual_buf2: Vec::with_capacity(512),
        }
    }
}

#[inline]
pub fn apply_single_trimmer(
    trimmer: &Trimmer,
    seq: &[u8],
    qual: &[u8],
    view: &mut ReadView,
    qual_override: &mut Vec<u8>,
    eff_qual: &mut Vec<i16>,
    illumina_scratch: &mut IlluminaScratch,
) {
    if !view.alive {
        return;
    }
    match trimmer {
        Trimmer::IlluminaClip(clipper) => {
            let s = view.slice(seq);
            let q = view.qual_slice(qual, qual_override);
            if let Some(k) = clipper.process_single(s, q, view.phred_offset, illumina_scratch) {
                if k > 0 {
                    view.trim_sub(0, k as usize);
                } else {
                    view.alive = false;
                }
            }
        }
        Trimmer::Leading { qual: min_q } => {
            let s = view.slice(seq);
            let q = view.qual_slice(qual, qual_override);
            let pos = simd::leading(s, q, view.phred_offset, *min_q);
            if pos >= s.len() {
                view.alive = false;
            } else {
                view.trim_sub(pos, s.len() - pos);
            }
        }
        Trimmer::Trailing { qual: min_q } => {
            let s = view.slice(seq);
            let q = view.qual_slice(qual, qual_override);
            let keep = simd::trailing(s, q, view.phred_offset, *min_q);
            if keep == 0 {
                view.alive = false;
            } else {
                view.trim_sub(0, keep);
            }
        }
        Trimmer::Crop { len } => {
            if view.len() >= *len {
                view.trim_sub(0, *len);
            }
        }
        Trimmer::HeadCrop { pos } => {
            let cur = view.len();
            if cur <= *pos {
                view.alive = false;
            } else {
                view.trim_sub(*pos, cur - *pos);
            }
        }
        Trimmer::MinLen { min_len } => {
            if view.len() < *min_len {
                view.alive = false;
            }
        }
        Trimmer::AvgQual { qual: min_q } => {
            let s = view.slice(seq);
            let q = view.qual_slice(qual, qual_override);
            let sum = simd::avgqual_sum(s, q, view.phred_offset);
            if sum < (*min_q as i64) * (s.len() as i64) {
                view.alive = false;
            }
        }
        Trimmer::SlidingWindow {
            window_length,
            required_quality,
        } => {
            let s = view.slice(seq);
            let q = view.qual_slice(qual, qual_override);
            let keep = simd::sliding_window(s, q, view.phred_offset, *window_length, *required_quality);
            if keep == 0 {
                view.alive = false;
            } else if keep < s.len() {
                view.trim_sub(0, keep);
            }
        }
        Trimmer::MaxInfo(tbl) => {
            let s = view.slice(seq);
            let q = view.qual_slice(qual, qual_override);
            simd::compute_eff_qual_i16(s, q, view.phred_offset, eff_qual);
            let mut accum_qual = 0i64;
            let mut max_score = -f64::MAX;
            let mut max_pos = 0usize;
            for (i, &qv) in eff_qual.iter().enumerate() {
                accum_qual = accum_qual.wrapping_add(tbl.qual_prob_at(qv));
                let score = tbl.length_score_at(i).wrapping_add(accum_qual);
                let sd = score as f64;
                if sd >= max_score {
                    max_score = sd;
                    max_pos = i + 1;
                }
            }
            if max_pos < 1 || max_score == 0.0f64 {
                view.alive = false;
            } else if max_pos < s.len() {
                view.trim_sub(0, max_pos);
            }
        }
        Trimmer::ToPhred33 => {
            if view.phred_offset != 33 {
                if view.qual_overridden {
                    simd::phred_shift_in_place(&mut qual_override[view.start..view.end], -31);
                } else {
                    qual_override.resize(seq.len(), 0);
                    simd::phred_shift_slice(
                        &qual[view.start..view.end],
                        &mut qual_override[view.start..view.end],
                        -31,
                    );
                    view.qual_overridden = true;
                }
                view.phred_offset = 33;
            }
        }
        Trimmer::ToPhred64 => {
            if view.phred_offset != 64 {
                if view.qual_overridden {
                    simd::phred_shift_in_place(&mut qual_override[view.start..view.end], 31);
                } else {
                    qual_override.resize(seq.len(), 0);
                    simd::phred_shift_slice(
                        &qual[view.start..view.end],
                        &mut qual_override[view.start..view.end],
                        31,
                    );
                    view.qual_overridden = true;
                }
                view.phred_offset = 64;
            }
        }
    }
}

pub fn apply_pipeline_se(
    trimmers: &[Trimmer],
    seq: &[u8],
    qual: &[u8],
    phred_offset: i32,
    scratch: &mut WorkerScratch,
) -> ReadView {
    let mut view = ReadView::new(seq.len(), phred_offset);
    for t in trimmers {
        if !view.alive {
            break;
        }
        apply_single_trimmer(
            t,
            seq,
            qual,
            &mut view,
            &mut scratch.qual_buf1,
            &mut scratch.eff_qual,
            &mut scratch.illumina,
        );
    }
    view
}

pub fn apply_pipeline_pe(
    trimmers: &[Trimmer],
    seq1: &[u8],
    qual1: &[u8],
    seq2: &[u8],
    qual2: &[u8],
    phred_offset: i32,
    scratch: &mut WorkerScratch,
) -> (ReadView, ReadView) {
    let mut v1 = ReadView::new(seq1.len(), phred_offset);
    let mut v2 = ReadView::new(seq2.len(), phred_offset);

    for t in trimmers {
        if !v1.alive && !v2.alive {
            break;
        }
        match t {
            Trimmer::IlluminaClip(clipper) => {
                let s1 = if v1.alive { Some(v1.slice(seq1)) } else { None };
                let q1 = if v1.alive {
                    Some(v1.qual_slice(qual1, &scratch.qual_buf1))
                } else {
                    None
                };
                let s2 = if v2.alive { Some(v2.slice(seq2)) } else { None };
                let q2 = if v2.alive {
                    Some(v2.qual_slice(qual2, &scratch.qual_buf2))
                } else {
                    None
                };
                let (k1, k2) = clipper.process_pair(
                    s1,
                    q1,
                    v1.phred_offset,
                    s2,
                    q2,
                    v2.phred_offset,
                    &mut scratch.illumina,
                );
                if let Some(k) = k1 {
                    if k > 0 {
                        v1.trim_sub(0, k as usize);
                    } else {
                        v1.alive = false;
                    }
                }
                if let Some(k) = k2 {
                    if k > 0 {
                        v2.trim_sub(0, k as usize);
                    } else {
                        v2.alive = false;
                    }
                }
            }
            other => {
                if v1.alive {
                    apply_single_trimmer(
                        other,
                        seq1,
                        qual1,
                        &mut v1,
                        &mut scratch.qual_buf1,
                        &mut scratch.eff_qual,
                        &mut scratch.illumina,
                    );
                }
                if v2.alive {
                    apply_single_trimmer(
                        other,
                        seq2,
                        qual2,
                        &mut v2,
                        &mut scratch.qual_buf2,
                        &mut scratch.eff_qual,
                        &mut scratch.illumina,
                    );
                }
            }
        }
    }

    (v1, v2)
}
