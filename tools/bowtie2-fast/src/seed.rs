use crate::index::FmIndex;

#[derive(Debug, Clone, Copy)]
pub struct SeedHitRange {
    /// Offset in read where the matched suffix starts (equals seed_off + remaining_pos).
    pub read_off: u16,
    /// Length of the matched suffix (`<= seed_len`).
    pub match_len: u16,
    pub is_rc: bool,
    pub lo: u32,
    pub hi: u32,
}

impl SeedHitRange {
    #[inline(always)]
    pub fn count(&self) -> u32 {
        self.hi - self.lo
    }
}

/// Interleaved batched exact backward search over `seeds` (up to 32 at a time)
/// with `_mm_prefetch` hiding L3/DRAM latency AND early-stop when `hi - lo <= 1`.
#[allow(clippy::too_many_arguments)]
pub fn search_seeds_batched(
    fm: &FmIndex,
    seq_fw: &[u8],
    seq_rc: &[u8],
    offsets: &[usize],
    seed_len: usize,
    do_fw: bool,
    do_rc: bool,
    early_stop_at_one: bool,
    out: &mut Vec<SeedHitRange>,
) {
    out.clear();
    let k = fm.ftab_chars as usize;
    let max_active = 32usize;

    #[derive(Clone, Copy)]
    struct State {
        read_off: u16,
        is_rc: bool,
        pos: u16, // remaining bases to match (0 = done)
        lo: u32,
        hi: u32,
    }

    let mut states = [State {
        read_off: 0,
        is_rc: false,
        pos: 0,
        lo: 0,
        hi: 0,
    }; 32];

    let mut jobs: [(bool, usize); 64] = [(false, 0); 64];
    let mut n_jobs = 0usize;
    for &off in offsets {
        if do_fw && off + seed_len <= seq_fw.len() && n_jobs < jobs.len() {
            jobs[n_jobs] = (false, off);
            n_jobs += 1;
        }
        if do_rc && off + seed_len <= seq_rc.len() && n_jobs < jobs.len() {
            jobs[n_jobs] = (true, off);
            n_jobs += 1;
        }
    }

    let mut job_cursor = 0usize;
    while job_cursor < n_jobs {
        let mut active = 0usize;
        while job_cursor < n_jobs && active < max_active {
            let (is_rc, off) = jobs[job_cursor];
            job_cursor += 1;
            let seq = if is_rc { seq_rc } else { seq_fw };
            let pat = &seq[off..off + seed_len];

            let mut has_n = false;
            for &b in pat {
                if b >= 4 {
                    has_n = true;
                    break;
                }
            }
            if has_n {
                continue;
            }

            let (lo, hi, pos) = if seed_len >= k {
                let mut code = 0usize;
                for &b in &pat[seed_len - k..seed_len] {
                    code = (code << 2) | (b as usize);
                }
                let (l, h) = fm.ftab_range(code);
                (l, h, seed_len - k)
            } else {
                (0, fm.bwt_len, seed_len)
            };

            if lo < hi {
                if pos == 0 || (early_stop_at_one && hi - lo == 1) {
                    out.push(SeedHitRange {
                        read_off: (off + pos) as u16,
                        match_len: (seed_len - pos) as u16,
                        is_rc,
                        lo,
                        hi,
                    });
                } else {
                    fm.prefetch_row(lo);
                    fm.prefetch_row(hi);
                    states[active] = State {
                        read_off: off as u16,
                        is_rc,
                        pos: pos as u16,
                        lo,
                        hi,
                    };
                    active += 1;
                }
            }
        }

        while active > 0 {
            let mut next_active = 0usize;
            for idx in 0..active {
                let mut st = states[idx];
                st.pos -= 1;
                let seq = if st.is_rc { seq_rc } else { seq_fw };
                let c = seq[st.read_off as usize + st.pos as usize];
                let (nlo, nhi) = if st.hi - st.lo == 1 {
                    match fm.lf_if_char(c, st.lo) {
                        Some(l) => (l, l + 1),
                        None => (0, 0),
                    }
                } else {
                    (fm.lf_step(c, st.lo), fm.lf_step(c, st.hi))
                };
                if nlo < nhi {
                    if st.pos == 0 || (early_stop_at_one && nhi - nlo == 1) {
                        out.push(SeedHitRange {
                            read_off: st.read_off + st.pos,
                            match_len: (seed_len as u16) - st.pos,
                            is_rc: st.is_rc,
                            lo: nlo,
                            hi: nhi,
                        });
                    } else {
                        st.lo = nlo;
                        st.hi = nhi;
                        fm.prefetch_row(nlo);
                        if nhi - nlo > 1 {
                            fm.prefetch_row(nhi);
                        }
                        states[next_active] = st;
                        next_active += 1;
                    }
                }
            }
            active = next_active;
        }
    }
}

/// 1-mismatch seed search (`-N 1`) using pigeonhole split.
#[allow(clippy::too_many_arguments)]
pub fn search_seeds_1mm(
    fwd: &FmIndex,
    rev: Option<&FmIndex>,
    seq_fw: &[u8],
    seq_rc: &[u8],
    offsets: &[usize],
    seed_len: usize,
    do_fw: bool,
    do_rc: bool,
    out: &mut Vec<SeedHitRange>,
) {
    search_seeds_batched(fwd, seq_fw, seq_rc, offsets, seed_len, do_fw, do_rc, false, out);

    let mid = seed_len / 2;
    let mut pat_buf = [0u8; 64];
    let mut rev_buf = [0u8; 64];

    for &is_rc in &[false, true] {
        if (!is_rc && !do_fw) || (is_rc && !do_rc) {
            continue;
        }
        let seq = if is_rc { seq_rc } else { seq_fw };
        for &off in offsets {
            if off + seed_len > seq.len() {
                continue;
            }
            let seed = &seq[off..off + seed_len];
            let mut n_count = 0usize;
            for &b in seed {
                if b >= 4 {
                    n_count += 1;
                }
            }
            if n_count > 1 {
                continue;
            }

            let right = &seed[mid..seed_len];
            if !right.iter().any(|&b| b >= 4) {
                let (rlo, rhi) = fwd.exact_search(right);
                if rlo < rhi {
                    let mut lo = rlo;
                    let mut hi = rhi;
                    for p in (0..mid).rev() {
                        let orig = seed[p];
                        for alt in 0..4u8 {
                            if alt == orig {
                                continue;
                            }
                            let mut blo = fwd.lf_step(alt, lo);
                            let mut bhi = fwd.lf_step(alt, hi);
                            let mut q = p;
                            while q > 0 && blo < bhi {
                                q -= 1;
                                let c = seed[q];
                                if c >= 4 {
                                    blo = 0;
                                    bhi = 0;
                                    break;
                                }
                                blo = fwd.lf_step(c, blo);
                                bhi = fwd.lf_step(c, bhi);
                            }
                            if blo < bhi {
                                out.push(SeedHitRange {
                                    read_off: off as u16,
                                    match_len: seed_len as u16,
                                    is_rc,
                                    lo: blo,
                                    hi: bhi,
                                });
                            }
                        }
                        if orig >= 4 {
                            break;
                        }
                        lo = fwd.lf_step(orig, lo);
                        hi = fwd.lf_step(orig, hi);
                        if lo >= hi {
                            break;
                        }
                    }
                }
            }

            let left = &seed[0..mid];
            if !left.iter().any(|&b| b >= 4) {
                let left_exists = if let Some(rfm) = rev {
                    for j in 0..mid {
                        rev_buf[j] = left[mid - 1 - j];
                    }
                    let (llo, lhi) = rfm.exact_search(&rev_buf[..mid]);
                    llo < lhi
                } else {
                    let (llo, lhi) = fwd.exact_search(left);
                    llo < lhi
                };
                if left_exists {
                    pat_buf[..seed_len].copy_from_slice(seed);
                    for p in mid..seed_len {
                        let orig = seed[p];
                        for alt in 0..4u8 {
                            if alt == orig {
                                continue;
                            }
                            pat_buf[p] = alt;
                            let (lo, hi) = fwd.exact_search(&pat_buf[..seed_len]);
                            if lo < hi {
                                out.push(SeedHitRange {
                                    read_off: off as u16,
                                    match_len: seed_len as u16,
                                    is_rc,
                                    lo,
                                    hi,
                                });
                            }
                        }
                        pat_buf[p] = orig;
                    }
                }
            }
        }
    }
}

/// Compute Bowtie 2 seed starting offsets for a read of length `read_len`.
pub fn compute_seed_offsets(read_len: usize, seed_len: usize, ival: usize, out: &mut Vec<usize>) {
    out.clear();
    if read_len == 0 {
        return;
    }
    let eff_len = seed_len.min(read_len);
    let step = ival.max(1);
    let mut off = 0usize;
    while off + eff_len <= read_len {
        out.push(off);
        off += step;
    }
    if let Some(&last) = out.last() {
        if last + eff_len < read_len && read_len - eff_len > last {
            let tail = read_len - eff_len;
            if tail - last >= step / 2 {
                out.push(tail);
            }
        }
    } else {
        out.push(0);
    }
}
