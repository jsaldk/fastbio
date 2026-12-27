// SPDX-License-Identifier: GPL-3.0-only
// Test-only insertion into src/align.rs. Reuse the stock BWT storage,
// LF primitive, scorer and SAM formatter. Port the two-strand search,
// singleton prefix verification and fragment boundary filter from exact.blood.
fn blood_exact(
    idx: &Bt2Index,
    cfg: &AlignConfig,
    fw: &[u8],
    rc: &[u8],
    min_score: i32,
) -> SeResult {
    let fm = &idx.fwd;
    let mut best = None;
    for (is_rc, pattern) in [(false, fw), (true, rc)] {
        let (mut lo, mut hi) = (0, fm.bwt_len);
        let mut rest = pattern.len();
        for &c in pattern.iter().rev() {
            assert!(c < 4);
            if lo + 1 >= hi {
                break;
            }
            rest -= 1;
            lo = fm.lf_step(c, lo);
            hi = if hi == fm.bwt_len {
                fm.fchr[c as usize + 1]
            } else {
                fm.lf_step(c, hi)
            };
        }
        for row in lo..hi {
            let Some(at) = fm.resolve_sa(row).checked_sub(rest as u32) else {
                continue;
            };
            let stop = idx.rstarts.partition_point(|f| f.joined_off <= at);
            let limit = idx.rstarts.get(stop).map_or(fm.len, |f| f.joined_off);
            if fw.len() > (limit - at) as usize {
                continue;
            }
            let (ref_idx, ref_pos) = idx.joined_to_ref(at);
            if idx.contig_slice(ref_idx)[ref_pos..ref_pos + rest] != pattern[..rest] {
                continue;
            }
            assert!(best.is_none(), "multiple exact hits");
            let traced = trace_exact_fast(fw.len(), 0, cfg.xeq);
            best = Some(Alignment {
                ref_idx,
                ref_pos,
                ref_consumed: fw.len(),
                is_rc,
                score: 0,
                second_score: None,
                mapq: calc_mapq_se(0, None, min_score, 0, false),
                cigar: traced.cigar,
                xm: 0,
                xo: 0,
                xg: 0,
                xn: 0,
                nm: 0,
                md: traced.md,
            });
        }
    }
    assert!(min_score == 0 || best.is_some(), "no exact hit at default score");
    SeResult { best, extras: Vec::new(), aligned_multi: false }
}
