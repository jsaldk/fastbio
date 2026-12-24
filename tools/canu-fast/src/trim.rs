use crate::overlap::Overlap;
use crate::seq::Read;

pub struct TrimStats {
    pub input_reads: usize,
    pub output_reads: usize,
    pub total_input_bp: u64,
    pub total_output_bp: u64,
}

/// Overlap-Based Trimming (OBT): keep the longest contiguous interval supported
/// by at least `min_support` independent overlaps.
pub fn trim_reads(
    reads: &[Read],
    overlaps: &[Overlap],
    min_read_len: usize,
    min_support: u16,
) -> (Vec<Read>, TrimStats) {
    let n = reads.len();
    let total_input_bp: u64 = reads.iter().map(|r| r.len() as u64).sum();
    let mut diff: Vec<Vec<i32>> = reads.iter().map(|r| vec![0i32; r.len() + 1]).collect();

    for ovl in overlaps {
        let a = ovl.a as usize;
        let b = ovl.b as usize;
        let ab = (ovl.a_bgn as usize).min(reads[a].len());
        let ae = (ovl.a_end as usize).min(reads[a].len());
        if ae > ab {
            diff[a][ab] += 1;
            diff[a][ae] -= 1;
        }
        let bb = (ovl.b_bgn as usize).min(reads[b].len());
        let be = (ovl.b_end as usize).min(reads[b].len());
        if be > bb {
            diff[b][bb] += 1;
            diff[b][be] -= 1;
        }
    }

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let r = &reads[i];
        let d = &diff[i];
        let mut cov = 0i32;
        let mut best_bgn = 0usize;
        let mut best_end = 0usize;
        let mut cur_bgn: Option<usize> = None;

        for pos in 0..r.len() {
            cov += d[pos];
            if cov >= min_support as i32 {
                if cur_bgn.is_none() {
                    cur_bgn = Some(pos);
                }
            } else if let Some(s) = cur_bgn.take() {
                if pos - s > best_end - best_bgn {
                    best_bgn = s;
                    best_end = pos;
                }
            }
        }
        if let Some(s) = cur_bgn {
            if r.len() - s > best_end - best_bgn {
                best_bgn = s;
                best_end = r.len();
            }
        }

        if best_end - best_bgn >= min_read_len {
            out.push(Read {
                id: r.id.clone(),
                seq: r.seq[best_bgn..best_end].to_vec(),
            });
        }
    }

    // Fallback if coverage is too low for strict support threshold: keep raw >= min_read_len.
    if out.is_empty() && min_support > 1 {
        return trim_reads(reads, overlaps, min_read_len, 1);
    }

    let total_output_bp: u64 = out.iter().map(|r| r.len() as u64).sum();
    let stats = TrimStats {
        input_reads: n,
        output_reads: out.len(),
        total_input_bp,
        total_output_bp,
    };
    (out, stats)
}
