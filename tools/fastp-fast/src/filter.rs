use crate::cli::Options;
use crate::simd::FpReadMetrics;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterResult {
    Pass,
    FailQuality,
    FailNBase,
    FailTooShort,
    FailTooLong,
    FailLowComplexity,
}

impl FilterResult {
    pub fn reason_tag(self) -> &'static str {
        match self {
            FilterResult::Pass => "",
            FilterResult::FailQuality => "failed_quality_filter",
            FilterResult::FailNBase => "failed_too_many_n_bases",
            FilterResult::FailTooShort => "failed_too_short",
            FilterResult::FailTooLong => "failed_too_long",
            FilterResult::FailLowComplexity => "failed_low_complexity",
        }
    }
}

/// Exact fastp 0.23.1 filtering evaluation order and boundaries:
/// 1. Quality (unqualified percent / average quality)
/// 2. N base limit
/// 3. Length (too short / too long)
/// 4. Low complexity
#[inline]
pub fn evaluate_filter(len: usize, m: &FpReadMetrics, opt: &Options) -> FilterResult {
    if len == 0 {
        return FilterResult::FailTooShort;
    }

    if !opt.disable_quality_filtering {
        // low_qual > (unqualified_percent_limit / 100.0) * len
        if (m.low_qual_bases as usize) * 100 > opt.unqualified_percent_limit * len {
            return FilterResult::FailQuality;
        }
        if opt.average_qual > 0 && (m.qual_sum as u64) < (opt.average_qual as u64) * (len as u64) {
            return FilterResult::FailQuality;
        }
        if (m.n_bases as usize) > opt.n_base_limit {
            return FilterResult::FailNBase;
        }
    }

    if !opt.disable_length_filtering {
        if len < opt.length_required {
            return FilterResult::FailTooShort;
        }
        if opt.length_limit > 0 && len > opt.length_limit {
            return FilterResult::FailTooLong;
        }
    }

    if opt.low_complexity_filter {
        if len <= 1 {
            return FilterResult::FailLowComplexity;
        }
        // fastp: (double)diff / (double)(len - 1) < threshold / 100.0
        if (m.complexity_diffs as usize) * 100 < opt.complexity_threshold * (len - 1) {
            return FilterResult::FailLowComplexity;
        }
    }

    FilterResult::Pass
}
