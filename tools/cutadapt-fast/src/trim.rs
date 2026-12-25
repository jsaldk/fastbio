use crate::adapter::{find_best_adapter, Adapter, AdapterMatch, AlignerScratch, MatchResult};
use crate::cli::{Action, Config, PairFilter};
use crate::simd;

#[derive(Clone, Debug, Default)]
pub struct RunStats {
    pub reads_processed: u64,
    pub r1_with_adapters: u64,
    pub r2_with_adapters: u64,
    pub reads_written: u64,
    pub reads_too_short: u64,
    pub reads_too_long: u64,
    pub reads_too_many_n: u64,
    pub reads_too_many_ee: u64,
    pub reads_discarded_casava: u64,
    pub reads_discarded_trimmed: u64,
    pub reads_discarded_untrimmed: u64,
    pub r1_bp_in: u64,
    pub r2_bp_in: u64,
    pub r1_bp_qual_trimmed: u64,
    pub r2_bp_qual_trimmed: u64,
    pub r1_bp_written: u64,
    pub r2_bp_written: u64,
    pub r1_revcomp: u64,
    pub r2_revcomp: u64,
    pub r1_adapter_counts: Vec<u64>,
    pub r2_adapter_counts: Vec<u64>,
}

impl RunStats {
    pub fn new(n_ad1: usize, n_ad2: usize) -> Self {
        Self {
            r1_adapter_counts: vec![0; n_ad1],
            r2_adapter_counts: vec![0; n_ad2],
            ..Self::default()
        }
    }

    pub fn merge(&mut self, other: &RunStats) {
        self.reads_processed += other.reads_processed;
        self.r1_with_adapters += other.r1_with_adapters;
        self.r2_with_adapters += other.r2_with_adapters;
        self.reads_written += other.reads_written;
        self.reads_too_short += other.reads_too_short;
        self.reads_too_long += other.reads_too_long;
        self.reads_too_many_n += other.reads_too_many_n;
        self.reads_too_many_ee += other.reads_too_many_ee;
        self.reads_discarded_casava += other.reads_discarded_casava;
        self.reads_discarded_trimmed += other.reads_discarded_trimmed;
        self.reads_discarded_untrimmed += other.reads_discarded_untrimmed;
        self.r1_bp_in += other.r1_bp_in;
        self.r2_bp_in += other.r2_bp_in;
        self.r1_bp_qual_trimmed += other.r1_bp_qual_trimmed;
        self.r2_bp_qual_trimmed += other.r2_bp_qual_trimmed;
        self.r1_bp_written += other.r1_bp_written;
        self.r2_bp_written += other.r2_bp_written;
        self.r1_revcomp += other.r1_revcomp;
        self.r2_revcomp += other.r2_revcomp;
        for (a, b) in self.r1_adapter_counts.iter_mut().zip(&other.r1_adapter_counts) {
            *a += *b;
        }
        for (a, b) in self.r2_adapter_counts.iter_mut().zip(&other.r2_adapter_counts) {
            *a += *b;
        }
    }
}

/// Reusable per-thread working buffer for modifying a single read with zero per-read allocations.
pub struct ReadWork {
    pub seq: Vec<u8>,
    pub qual: Vec<u8>,
    pub rc_seq: Vec<u8>,
    pub scratch: AlignerScratch,
    pub ee_lut: [f64; 256],
}

impl ReadWork {
    pub fn new(quality_base: i32) -> Self {
        let mut ee_lut = [0.0f64; 256];
        for (q, slot) in ee_lut.iter_mut().enumerate() {
            let phred = (q as i32) - quality_base;
            *slot = 10.0f64.powf(-(phred as f64) / 10.0);
        }
        Self {
            seq: Vec::with_capacity(512),
            qual: Vec::with_capacity(512),
            rc_seq: Vec::with_capacity(512),
            scratch: AlignerScratch::new(),
            ee_lut,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SingleModResult {
    pub start: usize,
    pub end: usize,
    pub has_adapter: bool,
    pub qual_trimmed: usize,
    pub used_mut_buf: bool,
    pub was_revcomp: bool,
    pub last_adapter_idx: Option<usize>,
}

/// Apply all Cutadapt 3.1 read modifications in exact upstream order:
/// 1. -u / -U unconditional cut
/// 2. -q / --nextseq-trim quality trimming
/// 3. Adapter removal (-a/-g/-b, up to -n times, --revcomp, --action)
/// 4. -l / --length shortening
/// 5. --trim-n
/// 6. --poly-a
/// 7. -z / --zero-cap
#[inline]
fn append_info_unmatched(
    info: &mut Vec<u8>,
    header: &[u8],
    seq: &[u8],
    qual: Option<&[u8]>,
) {
    info.extend_from_slice(header);
    info.extend_from_slice(b"\t-1\t");
    info.extend_from_slice(seq);
    info.push(b'\t');
    if let Some(q) = qual {
        info.extend_from_slice(q);
    }
    info.push(b'\n');
}

#[inline]
fn append_info_single_match(
    info: &mut Vec<u8>,
    header: &[u8],
    seq: &[u8],
    qual: Option<&[u8]>,
    sm: MatchResult,
    adapter_name: &str,
    suffix: Option<&str>,
) {
    let mut num_buf = [0u8; 24];
    info.extend_from_slice(header);
    info.push(b'\t');
    info.extend_from_slice(format_usize(sm.errors, &mut num_buf));
    info.push(b'\t');
    info.extend_from_slice(format_usize(sm.r_start, &mut num_buf));
    info.push(b'\t');
    info.extend_from_slice(format_usize(sm.r_stop, &mut num_buf));
    info.push(b'\t');
    info.extend_from_slice(&seq[..sm.r_start]);
    info.push(b'\t');
    info.extend_from_slice(&seq[sm.r_start..sm.r_stop]);
    info.push(b'\t');
    info.extend_from_slice(&seq[sm.r_stop..]);
    info.push(b'\t');
    info.extend_from_slice(adapter_name.as_bytes());
    if let Some(suf) = suffix {
        info.extend_from_slice(suf.as_bytes());
    }
    info.push(b'\t');
    if let Some(q) = qual {
        info.extend_from_slice(&q[..sm.r_start]);
    }
    info.push(b'\t');
    if let Some(q) = qual {
        info.extend_from_slice(&q[sm.r_start..sm.r_stop]);
    }
    info.push(b'\t');
    if let Some(q) = qual {
        info.extend_from_slice(&q[sm.r_stop..]);
    }
    info.push(b'\n');
}

#[inline]
fn append_info_adapter_match(
    info: &mut Vec<u8>,
    header: &[u8],
    seq: &[u8],
    qual: Option<&[u8]>,
    m: AdapterMatch,
    adapter_name: &str,
) {
    match m {
        AdapterMatch::Single(sm) => {
            append_info_single_match(info, header, seq, qual, sm, adapter_name, None);
        }
        AdapterMatch::Linked(lm) => {
            let mut front_stop = 0usize;
            if let Some(fm) = lm.front {
                append_info_single_match(info, header, seq, qual, fm, adapter_name, Some(";1"));
                front_stop = fm.r_stop;
            }
            if let Some(mut bm) = lm.back {
                let rem_seq = &seq[front_stop..];
                let rem_qual = qual.map(|q| &q[front_stop..]);
                bm.r_start = bm.r_start.saturating_sub(front_stop);
                bm.r_stop = bm.r_stop.saturating_sub(front_stop);
                append_info_single_match(info, header, rem_seq, rem_qual, bm, adapter_name, Some(";2"));
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn modify_single_read<'a>(
    header: &'a [u8],
    seq_in: &'a [u8],
    qual_in: Option<&'a [u8]>,
    adapters: &[Adapter],
    cuts: &[i32],
    cfg: &Config,
    work: &mut ReadWork,
    adapter_counts: &mut [u64],
    mut info_out: Option<&mut Vec<u8>>,
) -> SingleModResult {
    let mut start = 0usize;
    let mut end = seq_in.len();

    // 1. Unconditional cuts (-u / -U)
    for &c in cuts {
        if c > 0 {
            let cut = (c as usize).min(end - start);
            start += cut;
        } else if c < 0 {
            let cut = ((-c) as usize).min(end - start);
            end -= cut;
        }
    }

    // 2. Quality trimming (-q and/or --nextseq-trim)
    let mut qual_trimmed = 0usize;
    if let Some(q_all) = qual_in {
        if let Some(q5) = cfg.qual_cutoff_5p {
            let s = &q_all[start..end];
            let trim5 = simd::qual_trim_5p(s, q5, cfg.quality_base);
            start += trim5;
            qual_trimmed += trim5;
        }
        if let Some(q3) = cfg.qual_cutoff_3p {
            let s = &q_all[start..end];
            let new_len = simd::qual_trim_3p(s, q3, cfg.quality_base);
            qual_trimmed += s.len() - new_len;
            end = start + new_len;
        }
        if let Some(ns) = cfg.nextseq_trim {
            let sq = &seq_in[start..end];
            let qq = &q_all[start..end];
            let new_len = simd::nextseq_trim_3p(sq, qq, ns, cfg.quality_base);
            qual_trimmed += sq.len() - new_len;
            end = start + new_len;
        }
    }

    // 3. Adapter trimming (up to cfg.times rounds)
    let mut has_adapter = false;
    let mut used_mut_buf = false;
    let mut was_revcomp = false;
    let mut last_adapter_idx: Option<usize> = None;

    if !adapters.is_empty() && cfg.times > 0 && start < end {
        let needs_mut = matches!(cfg.action, Action::Mask | Action::Lowercase) || cfg.revcomp;

        if !needs_mut && cfg.times == 1 {
            // Ultra-fast zero-copy single-round path (handles >95% of real workloads!)
            let cur = &seq_in[start..end];
            if let Some((ad_idx, m)) = find_best_adapter(adapters, cur, &mut work.scratch) {
                has_adapter = true;
                last_adapter_idx = Some(ad_idx);
                if ad_idx < adapter_counts.len() {
                    adapter_counts[ad_idx] += 1;
                }
                if let Some(ref mut info) = info_out {
                    let cur_q = qual_in.map(|q| &q[start..end]);
                    append_info_adapter_match(info, header, cur, cur_q, m, adapters[ad_idx].name());
                }
                let (ns, ne) = apply_slice_action(start, end, m, cfg.action);
                start = ns;
                end = ne;
            }
        } else if !needs_mut {
            // Multi-round zero-copy path (-n > 1 with trim/retain/none)
            for _ in 0..cfg.times {
                if start >= end {
                    break;
                }
                let cur = &seq_in[start..end];
                if let Some((ad_idx, m)) = find_best_adapter(adapters, cur, &mut work.scratch) {
                    has_adapter = true;
                    last_adapter_idx = Some(ad_idx);
                    if ad_idx < adapter_counts.len() {
                        adapter_counts[ad_idx] += 1;
                    }
                    if let Some(ref mut info) = info_out {
                        let cur_q = qual_in.map(|q| &q[start..end]);
                        append_info_adapter_match(
                            info,
                            header,
                            cur,
                            cur_q,
                            m,
                            adapters[ad_idx].name(),
                        );
                    }
                    let (ns, ne) = apply_slice_action(start, end, m, cfg.action);
                    start = ns;
                    end = ne;
                    if cfg.action == Action::None {
                        break;
                    }
                } else {
                    break;
                }
            }
        } else {
            // Mutable buffer path (mask / lowercase / revcomp)
            work.seq.clear();
            work.seq.extend_from_slice(&seq_in[start..end]);
            if cfg.action == Action::Lowercase {
                for b in &mut work.seq {
                    *b = b.to_ascii_uppercase();
                }
            }
            if let Some(q_all) = qual_in {
                work.qual.clear();
                work.qual.extend_from_slice(&q_all[start..end]);
            }
            used_mut_buf = true;
            start = 0;
            end = work.seq.len();

            if cfg.revcomp {
                // Compare forward best vs revcomp best on first round
                let fwd_best = find_best_adapter(adapters, &work.seq[start..end], &mut work.scratch);
                simd::revcomp_into(&work.seq[start..end], &mut work.rc_seq);
                let rc_best = find_best_adapter(adapters, &work.rc_seq, &mut work.scratch);

                let pick_rc = match (fwd_best, rc_best) {
                    (None, Some(_)) => true,
                    (Some((_, fm)), Some((_, rm))) => {
                        rm.matches() > fm.matches()
                            || (rm.matches() == fm.matches() && rm.errors() < fm.errors())
                    }
                    _ => false,
                };

                if pick_rc {
                    was_revcomp = true;
                    std::mem::swap(&mut work.seq, &mut work.rc_seq);
                    if qual_in.is_some() {
                        work.qual.reverse();
                    }
                    if let Some((ad_idx, m)) = rc_best {
                        has_adapter = true;
                        last_adapter_idx = Some(ad_idx);
                        if ad_idx < adapter_counts.len() {
                            adapter_counts[ad_idx] += 1;
                        }
                        if let Some(ref mut info) = info_out {
                            let cur_q = if qual_in.is_some() {
                                Some(&work.qual[start..end])
                            } else {
                                None
                            };
                            append_info_adapter_match(
                                info,
                                header,
                                &work.seq[start..end],
                                cur_q,
                                m,
                                adapters[ad_idx].name(),
                            );
                        }
                        let (ns, ne) = apply_mut_action(&mut work.seq, start, end, m, cfg.action);
                        start = ns;
                        end = ne;
                    }
                } else if let Some((ad_idx, m)) = fwd_best {
                    has_adapter = true;
                    last_adapter_idx = Some(ad_idx);
                    if ad_idx < adapter_counts.len() {
                        adapter_counts[ad_idx] += 1;
                    }
                    if let Some(ref mut info) = info_out {
                        let cur_q = if qual_in.is_some() {
                            Some(&work.qual[start..end])
                        } else {
                            None
                        };
                        append_info_adapter_match(
                            info,
                            header,
                            &work.seq[start..end],
                            cur_q,
                            m,
                            adapters[ad_idx].name(),
                        );
                    }
                    let (ns, ne) = apply_mut_action(&mut work.seq, start, end, m, cfg.action);
                    start = ns;
                    end = ne;
                }

                // Additional rounds if -n > 1
                if has_adapter && cfg.action != Action::None {
                    for _ in 1..cfg.times {
                        if start >= end {
                            break;
                        }
                        if let Some((ad_idx, m)) =
                            find_best_adapter(adapters, &work.seq[start..end], &mut work.scratch)
                        {
                            last_adapter_idx = Some(ad_idx);
                            if ad_idx < adapter_counts.len() {
                                adapter_counts[ad_idx] += 1;
                            }
                            if let Some(ref mut info) = info_out {
                                let cur_q = if qual_in.is_some() {
                                    Some(&work.qual[start..end])
                                } else {
                                    None
                                };
                                append_info_adapter_match(
                                    info,
                                    header,
                                    &work.seq[start..end],
                                    cur_q,
                                    m,
                                    adapters[ad_idx].name(),
                                );
                            }
                            let (ns, ne) =
                                apply_mut_action(&mut work.seq, start, end, m, cfg.action);
                            start = ns;
                            end = ne;
                        } else {
                            break;
                        }
                    }
                }
            } else {
                for _ in 0..cfg.times {
                    if start >= end {
                        break;
                    }
                    if let Some((ad_idx, m)) =
                        find_best_adapter(adapters, &work.seq[start..end], &mut work.scratch)
                    {
                        has_adapter = true;
                        last_adapter_idx = Some(ad_idx);
                        if ad_idx < adapter_counts.len() {
                            adapter_counts[ad_idx] += 1;
                        }
                        if let Some(ref mut info) = info_out {
                            let cur_q = if qual_in.is_some() {
                                Some(&work.qual[start..end])
                            } else {
                                None
                            };
                            append_info_adapter_match(
                                info,
                                header,
                                &work.seq[start..end],
                                cur_q,
                                m,
                                adapters[ad_idx].name(),
                            );
                        }
                        let (ns, ne) = apply_mut_action(&mut work.seq, start, end, m, cfg.action);
                        start = ns;
                        end = ne;
                        if cfg.action == Action::None {
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }
        }
    }

    if !has_adapter {
        if let Some(ref mut info) = info_out {
            let cur_s: &[u8] = if used_mut_buf {
                &work.seq[start..end]
            } else {
                &seq_in[start..end]
            };
            let cur_q: Option<&[u8]> = qual_in.map(|q| {
                if used_mut_buf {
                    &work.qual[start..end]
                } else {
                    &q[start..end]
                }
            });
            append_info_unmatched(info, header, cur_s, cur_q);
        }
    }

    // 4. Shorten (-l / --length)
    if let Some(len) = cfg.shorten_length {
        if len >= 0 {
            let l = len as usize;
            if end - start > l {
                end = start + l;
            }
        } else {
            let l = (-len) as usize;
            if end - start > l {
                start = end - l;
            }
        }
    }

    // 5. --trim-n (Cutadapt 3.1 trims uppercase 'N' ends only)
    if cfg.trim_n && start < end {
        let s: &[u8] = if used_mut_buf { &work.seq } else { seq_in };
        while start < end && s[start] == b'N' {
            start += 1;
        }
        while end > start && s[end - 1] == b'N' {
            end -= 1;
        }
    }

    // 6. --poly-a (trim 3' poly-A tail of >=3 A's, allowing ~20% non-A error-tolerant scoring)
    if cfg.poly_a && start < end {
        let s: &[u8] = if used_mut_buf { &work.seq } else { seq_in };
        let new_end = trim_poly_a_3p(&s[start..end]);
        if new_end < end - start {
            end = start + new_end;
        }
    }

    // 7. --zero-cap
    if cfg.zero_cap {
        if let Some(q_all) = qual_in {
            if !used_mut_buf {
                work.seq.clear();
                work.seq.extend_from_slice(&seq_in[start..end]);
                work.qual.clear();
                work.qual.extend_from_slice(&q_all[start..end]);
                used_mut_buf = true;
                start = 0;
                end = work.seq.len();
            }
            let min_q = cfg.quality_base as u8;
            for q in &mut work.qual[start..end] {
                if *q < min_q {
                    *q = min_q;
                }
            }
        }
    }

    SingleModResult {
        start,
        end,
        has_adapter,
        qual_trimmed,
        used_mut_buf,
        was_revcomp,
        last_adapter_idx,
    }
}

#[inline]
fn apply_slice_action(start: usize, end: usize, m: AdapterMatch, action: Action) -> (usize, usize) {
    match action {
        Action::None => (start, end),
        Action::Trim => match m {
            AdapterMatch::Single(sm) => {
                if sm.trim_front {
                    (start + sm.r_stop, end)
                } else {
                    (start, start + sm.r_start)
                }
            }
            AdapterMatch::Linked(lm) => {
                let ns = lm.front.map(|f| start + f.r_stop).unwrap_or(start);
                let ne = lm.back.map(|b| start + b.r_start).unwrap_or(end);
                (ns, ne.max(ns))
            }
        },
        Action::Retain => match m {
            AdapterMatch::Single(sm) => {
                if sm.trim_front {
                    (start + sm.r_start, end)
                } else {
                    (start, start + sm.r_stop)
                }
            }
            AdapterMatch::Linked(lm) => {
                let ns = lm.front.map(|f| start + f.r_start).unwrap_or(start);
                let ne = lm.back.map(|b| start + b.r_stop).unwrap_or(end);
                (ns, ne.max(ns))
            }
        },
        Action::Mask | Action::Lowercase => (start, end),
    }
}

fn apply_mut_action(
    seq: &mut [u8],
    start: usize,
    end: usize,
    m: AdapterMatch,
    action: Action,
) -> (usize, usize) {
    match action {
        Action::Trim | Action::Retain | Action::None => apply_slice_action(start, end, m, action),
        Action::Mask => {
            let apply_one = |seq: &mut [u8], sm: MatchResult| {
                if sm.trim_front {
                    for b in &mut seq[start..start + sm.r_stop] {
                        *b = b'N';
                    }
                } else {
                    for b in &mut seq[start + sm.r_start..end] {
                        *b = b'N';
                    }
                }
            };
            match m {
                AdapterMatch::Single(sm) => apply_one(seq, sm),
                AdapterMatch::Linked(lm) => {
                    if let Some(f) = lm.front {
                        apply_one(seq, f);
                    }
                    if let Some(b) = lm.back {
                        apply_one(seq, b);
                    }
                }
            }
            (start, end)
        }
        Action::Lowercase => {
            let apply_one = |seq: &mut [u8], sm: MatchResult| {
                if sm.trim_front {
                    for b in &mut seq[start..start + sm.r_stop] {
                        *b = b.to_ascii_lowercase();
                    }
                } else {
                    for b in &mut seq[start + sm.r_start..end] {
                        *b = b.to_ascii_lowercase();
                    }
                }
            };
            match m {
                AdapterMatch::Single(sm) => apply_one(seq, sm),
                AdapterMatch::Linked(lm) => {
                    if let Some(f) = lm.front {
                        apply_one(seq, f);
                    }
                    if let Some(b) = lm.back {
                        apply_one(seq, b);
                    }
                }
            }
            (start, end)
        }
    }
}

/// 3' poly-A tail trimmer (Cutadapt 4.x style running-sum poly-A score: +1 for A, -2 for non-A, min 3 A's).
#[inline]
fn trim_poly_a_3p(seq: &[u8]) -> usize {
    let mut score: i32 = 0;
    let mut best_score: i32 = 0;
    let mut best_idx = seq.len();
    for i in (0..seq.len()).rev() {
        if (seq[i] & 0xDF) == b'A' {
            score += 1;
        } else {
            score -= 2;
        }
        if score > best_score {
            best_score = score;
            best_idx = i;
        }
        if score < best_score - 20 {
            break;
        }
    }
    if best_score >= 3 {
        best_idx
    } else {
        seq.len()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterVerdict {
    Keep,
    TooShort,
    TooLong,
    TooManyN,
    TooManyEe,
    DiscardedCasava,
    DiscardedTrimmed,
    DiscardedUntrimmed,
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn evaluate_single_filter(
    header: &[u8],
    seq: &[u8],
    qual: Option<&[u8]>,
    has_adapter: bool,
    min_len: Option<usize>,
    max_len: Option<usize>,
    cfg: &Config,
    ee_lut: &[f64; 256],
) -> FilterVerdict {
    if let Some(m) = min_len {
        if seq.len() < m {
            return FilterVerdict::TooShort;
        }
    }
    if let Some(m) = max_len {
        if seq.len() > m {
            return FilterVerdict::TooLong;
        }
    }
    if let Some(max_n) = cfg.max_n {
        let n_cnt = simd::count_n(seq);
        let limit = if max_n < 1.0 {
            max_n * (seq.len() as f64)
        } else {
            max_n
        };
        if (n_cnt as f64) > limit {
            return FilterVerdict::TooManyN;
        }
    }
    if let Some(max_ee) = cfg.max_expected_errors {
        if let Some(q) = qual {
            let mut ee = 0.0f64;
            for &b in q {
                ee += ee_lut[b as usize];
            }
            if ee > max_ee {
                return FilterVerdict::TooManyEe;
            }
        }
    }
    if cfg.discard_casava && is_casava_filtered(header) {
        return FilterVerdict::DiscardedCasava;
    }
    if cfg.discard_trimmed && has_adapter {
        return FilterVerdict::DiscardedTrimmed;
    }
    if cfg.discard_untrimmed && !has_adapter {
        return FilterVerdict::DiscardedUntrimmed;
    }
    FilterVerdict::Keep
}

#[inline]
fn is_casava_filtered(header: &[u8]) -> bool {
    if let Some(sp) = memchr::memchr(b' ', header) {
        let desc = &header[sp + 1..];
        let mut colons = 0;
        for (i, &b) in desc.iter().enumerate() {
            if b == b':' {
                colons += 1;
                if colons == 1 && i + 2 < desc.len() && desc[i + 1] == b'Y' && desc[i + 2] == b':'
                {
                    return true;
                }
            }
        }
    }
    false
}

#[inline]
pub fn combine_pair_verdict(
    v1: FilterVerdict,
    v2: FilterVerdict,
    pf: PairFilter,
) -> FilterVerdict {
    match pf {
        PairFilter::First => v1,
        PairFilter::Any => {
            if v1 != FilterVerdict::Keep {
                v1
            } else {
                v2
            }
        }
        PairFilter::Both => {
            if v1 != FilterVerdict::Keep && v2 != FilterVerdict::Keep {
                v1
            } else {
                FilterVerdict::Keep
            }
        }
    }
}

/// Format read header with optional prefix/suffix/strip-suffix/length-tag/rc suffix into `out`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn write_formatted_record(
    out: &mut Vec<u8>,
    is_fastq: bool,
    header_raw: &[u8],
    seq: &[u8],
    qual: Option<&[u8]>,
    was_revcomp: bool,
    adapter_name: Option<&str>,
    cfg: &Config,
) {
    let has_header_mods = cfg.prefix.is_some()
        || cfg.suffix.is_some()
        || !cfg.strip_suffixes.is_empty()
        || cfg.length_tag.is_some()
        || was_revcomp;

    let lead = if is_fastq && !cfg.fasta_output {
        b'@'
    } else {
        b'>'
    };
    out.push(lead);

    if !has_header_mods {
        out.extend_from_slice(header_raw);
    } else {
        // Split into name and optional description at first whitespace
        let sp = header_raw
            .iter()
            .position(|&b| b == b' ' || b == b'\t')
            .unwrap_or(header_raw.len());
        let mut name = &header_raw[..sp];
        let desc = &header_raw[sp..];

        for suf in &cfg.strip_suffixes {
            if name.ends_with(suf.as_bytes()) {
                name = &name[..name.len() - suf.len()];
            }
        }

        if let Some(ref pre) = cfg.prefix {
            if pre.contains("{name}") {
                let rep = pre.replace("{name}", adapter_name.unwrap_or("no_adapter"));
                out.extend_from_slice(rep.as_bytes());
            } else {
                out.extend_from_slice(pre.as_bytes());
            }
        }
        out.extend_from_slice(name);
        if let Some(ref suf) = cfg.suffix {
            if suf.contains("{name}") {
                let rep = suf.replace("{name}", adapter_name.unwrap_or("no_adapter"));
                out.extend_from_slice(rep.as_bytes());
            } else {
                out.extend_from_slice(suf.as_bytes());
            }
        }

        if let Some(ref tag) = cfg.length_tag {
            let tb = tag.as_bytes();
            if let Some(pos) = find_subslice(desc, tb) {
                out.extend_from_slice(&desc[..pos + tb.len()]);
                let mut digit_end = pos + tb.len();
                while digit_end < desc.len() && desc[digit_end].is_ascii_digit() {
                    digit_end += 1;
                }
                let mut len_buf = [0u8; 24];
                let s = format_usize(seq.len(), &mut len_buf);
                out.extend_from_slice(s);
                out.extend_from_slice(&desc[digit_end..]);
            } else {
                out.extend_from_slice(desc);
            }
        } else {
            out.extend_from_slice(desc);
        }

        if was_revcomp {
            out.extend_from_slice(b" rc");
        }
    }

    out.push(b'\n');
    out.extend_from_slice(seq);
    out.push(b'\n');
    if is_fastq && !cfg.fasta_output {
        out.extend_from_slice(b"+\n");
        if let Some(q) = qual {
            out.extend_from_slice(q);
        }
        out.push(b'\n');
    }
}

fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn format_usize(mut v: usize, buf: &mut [u8; 24]) -> &[u8] {
    if v == 0 {
        buf[23] = b'0';
        return &buf[23..];
    }
    let mut i = 24;
    while v > 0 {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    &buf[i..]
}
