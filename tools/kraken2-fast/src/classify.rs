//! Classification core. The k-mer stage (CPU engine here, CUDA engine in
//! gpu.rs) turns each fragment into run-length encoded per-k-mer taxa
//! ("runs"), exactly the `taxa` vector of upstream `ClassifySequence` with
//! equal neighbours merged. The shared post-processing (`ResolveTree`, hit
//! list, Kraken output line) works on those runs.

use crate::db::{murmur3, CompactHashTable, Taxonomy};
use crate::scanner::{translate_to_all_frames, ScanParams, AMBIG_MIN};
use crate::util::push_u64;

pub const T_MATE: u32 = u32::MAX;
pub const T_FRAME: u32 = u32::MAX - 1;
pub const T_AMBIG: u32 = u32::MAX - 2;

#[derive(Clone, Debug)]
pub struct ClassifyOpts {
    pub quick: bool,
    pub confidence: f64,
    pub min_hit_groups: i64,
    pub paired: bool,
    pub translated: bool,
    pub print_names: bool,
    pub min_quality: i32,
    pub min_hash_value: u64,
}

/// A run of identical consecutive entries of upstream's `taxa` vector
/// (layout shared with the CUDA library).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Run {
    pub code: u32,
    pub count: u32,
}

/// Per-fragment output of the k-mer stage: `runs[start..start+len]`.
#[derive(Clone, Copy, Debug, Default)]
pub struct FragRuns {
    pub start: usize,
    pub len: usize,
    pub hit_groups: i64,
}

#[inline(always)]
pub fn push_run(runs: &mut Vec<Run>, start: usize, code: u32) {
    if runs.len() > start {
        let last = runs.last_mut().unwrap();
        if last.code == code {
            last.count += 1;
            return;
        }
    }
    runs.push(Run { code, count: 1 });
}

/// One scan unit: a mate (DNA) or a reading frame (translated search);
/// its minimizer runs are `run_vals/run_ends[run_start..run_end]`.
#[derive(Clone, Copy)]
struct Unit {
    run_start: usize,
    run_end: usize,
    /// marker pushed after this unit (0 = none)
    marker: u32,
}

#[derive(Default)]
pub struct Workspace {
    run_vals: Vec<u64>,
    run_ends: Vec<u32>,
    units: Vec<Unit>,
    frag_units: Vec<(usize, usize)>,
    lk_hc: Vec<u64>,
    lk_idx: Vec<u64>,
    lk_val: Vec<u32>,
    frames: [Vec<u8>; 6],
}

/// Process fragments in groups of about this many minimizer runs, so the hash
/// probes of a whole group go through the prefetching probe kernel together.
const GROUP_RUNS: usize = 1 << 13;

pub struct CpuEngine<'a> {
    pub hash: &'a CompactHashTable,
    pub params: &'a ScanParams,
    pub opts: &'a ClassifyOpts,
}

impl<'a> CpuEngine<'a> {
    /// Classify `frags` (each one or two mates); append each fragment's runs
    /// to `runs` and its record to `out`.
    pub fn run<'s>(
        &self,
        frags: &[(&'s [u8], Option<&'s [u8]>)],
        ws: &mut Workspace,
        runs: &mut Vec<Run>,
        out: &mut Vec<FragRuns>,
    ) {
        let mut g0 = 0;
        while g0 < frags.len() {
            ws.run_vals.clear();
            ws.run_ends.clear();
            ws.units.clear();
            ws.frag_units.clear();
            let t = crate::prof::start();
            let mut g1 = g0;
            while g1 < frags.len() && (g1 == g0 || ws.run_vals.len() < GROUP_RUNS) {
                let (m1, m2) = frags[g1];
                let u0 = ws.units.len();
                self.add_mate(m1, ws, if self.opts.paired { T_MATE } else { 0 });
                if self.opts.paired {
                    self.add_mate(m2.unwrap_or(&[]), ws, 0);
                }
                ws.frag_units.push((u0, ws.units.len()));
                g1 += 1;
            }
            t.stop(crate::prof::SCAN);
            let t = crate::prof::start();
            self.lookup_group(ws);
            t.stop(crate::prof::PROBE);
            let t = crate::prof::start();
            self.assemble_group(ws, runs, out);
            t.stop(crate::prof::ASSEMBLE);
            g0 = g1;
        }
    }

    fn add_mate(&self, seq: &[u8], ws: &mut Workspace, mate_marker: u32) {
        if self.opts.translated {
            translate_to_all_frames(seq, &mut ws.frames);
            for f in 0..6 {
                let s = ws.run_vals.len();
                self.params.scan_runs(&ws.frames[f], &mut ws.run_vals, &mut ws.run_ends);
                let marker = if f != 5 { T_FRAME } else { mate_marker };
                ws.units.push(Unit { run_start: s, run_end: ws.run_vals.len(), marker });
            }
        } else {
            let s = ws.run_vals.len();
            self.params.scan_runs(seq, &mut ws.run_vals, &mut ws.run_ends);
            ws.units.push(Unit { run_start: s, run_end: ws.run_vals.len(), marker: mate_marker });
        }
    }

    /// Collect one probe per non-ambiguous run, then resolve them with the
    /// prefetching SIMD probe kernel. `scan_runs` guarantees consecutive runs
    /// within a unit have distinct minimizers, so no dedup check is needed.
    fn lookup_group(&self, ws: &mut Workspace) {
        let cap = ws.run_vals.len();
        ws.lk_hc.clear();
        ws.lk_idx.clear();
        ws.lk_hc.reserve(cap);
        ws.lk_idx.reserve(cap);
        let min_hash = self.opts.min_hash_value;
        let fmod = &self.hash.fmod;
        let mut n = 0usize;
        unsafe {
            let hc_ptr = ws.lk_hc.as_mut_ptr();
            let idx_ptr = ws.lk_idx.as_mut_ptr();
            let vals = ws.run_vals.as_ptr();
            if min_hash == 0 {
                for u in &ws.units {
                    for r in u.run_start..u.run_end {
                        let m = *vals.add(r);
                        if m == AMBIG_MIN {
                            continue;
                        }
                        let hc = murmur3(m);
                        *hc_ptr.add(n) = hc;
                        *idx_ptr.add(n) = fmod.rem(hc);
                        n += 1;
                    }
                }
            } else {
                for u in &ws.units {
                    for r in u.run_start..u.run_end {
                        let m = *vals.add(r);
                        if m == AMBIG_MIN {
                            continue;
                        }
                        let hc = murmur3(m);
                        *hc_ptr.add(n) = hc;
                        *idx_ptr.add(n) = if hc < min_hash { u64::MAX } else { fmod.rem(hc) };
                        n += 1;
                    }
                }
            }
            ws.lk_hc.set_len(n);
            ws.lk_idx.set_len(n);
        }
        ws.lk_val.clear();
        ws.lk_val.reserve(n);
        // SAFETY: probe_batch unconditionally writes every element of out[0..n].
        #[allow(clippy::uninit_vec)]
        unsafe { ws.lk_val.set_len(n); }
        let t = crate::prof::start();
        crate::simd::probe_batch(
            self.hash.cells,
            self.hash.capacity,
            self.hash.value_bits,
            &ws.lk_hc,
            &ws.lk_idx,
            &mut ws.lk_val,
            min_hash == 0,
        );
        t.stop(crate::prof::PROBE_KERNEL);
    }

    /// Replay the minimizer runs with the resolved probes into upstream's
    /// `taxa` (as runs), honouring quick mode's early stop. Within a run the
    /// taxon and the hit-group count are constant, so a quick-mode stop always
    /// falls on the first k-mer of a run.
    fn assemble_group(&self, ws: &Workspace, runs: &mut Vec<Run>, out: &mut Vec<FragRuns>) {
        let quick = self.opts.quick;
        let mhg = self.opts.min_hit_groups;
        let mut li = 0usize;
        let vals = ws.run_vals.as_ptr();
        let ends = ws.run_ends.as_ptr();
        let lk = ws.lk_val.as_ptr();
        if !quick {
            for &(u0, u1) in &ws.frag_units {
                let start = runs.len();
                let mut hit_groups: i64 = 0;
                for u in &ws.units[u0..u1] {
                    let mut prev_end = 0u32;
                    for r in u.run_start..u.run_end {
                        let m = unsafe { *vals.add(r) };
                        let end = unsafe { *ends.add(r) };
                        let count = end - prev_end;
                        prev_end = end;
                        let code = if m == AMBIG_MIN {
                            T_AMBIG
                        } else {
                            let t = unsafe { *lk.add(li) };
                            li += 1;
                            hit_groups += (t != 0) as i64;
                            t
                        };
                        if runs.len() > start {
                            let l = runs.len() - 1;
                            if runs[l].code == code {
                                runs[l].count += count;
                                continue;
                            }
                        }
                        runs.push(Run { code, count });
                    }
                    if u.marker != 0 {
                        push_run(runs, start, u.marker);
                    }
                }
                out.push(FragRuns { start, len: runs.len() - start, hit_groups });
            }
        } else {
            for &(u0, u1) in &ws.frag_units {
                let start = runs.len();
                let mut hit_groups: i64 = 0;
                let mut stopped = false;
                for u in &ws.units[u0..u1] {
                    let mut prev_end = 0u32;
                    for r in u.run_start..u.run_end {
                        let m = unsafe { *vals.add(r) };
                        let end = unsafe { *ends.add(r) };
                        let count = end - prev_end;
                        prev_end = end;
                        let code = if m == AMBIG_MIN {
                            T_AMBIG
                        } else {
                            let t = unsafe { *lk.add(li) };
                            li += 1;
                            hit_groups += (t != 0) as i64;
                            t
                        };
                        if stopped {
                            continue;
                        }
                        if code != 0 && code != T_AMBIG && hit_groups >= mhg {
                            stopped = true;
                            continue;
                        }
                        if runs.len() > start {
                            let l = runs.len() - 1;
                            if runs[l].code == code {
                                runs[l].count += count;
                                continue;
                            }
                        }
                        runs.push(Run { code, count });
                    }
                    if !stopped && u.marker != 0 {
                        push_run(runs, start, u.marker);
                    }
                }
                out.push(FragRuns { start, len: runs.len() - start, hit_groups });
            }
        }
        debug_assert_eq!(li, ws.lk_val.len());
    }
}

/// Hit counts of a fragment (real taxa only), as `(taxon, count)`.
pub fn hit_counts(runs: &[Run], counts: &mut Vec<(u32, u64)>) {
    counts.clear();
    for r in runs {
        let t = r.code;
        if t == 0 || t >= T_AMBIG {
            continue;
        }
        match counts.iter_mut().find(|e| e.0 == t) {
            Some(e) => e.1 += r.count as u64,
            None => counts.push((t, r.count as u64)),
        }
    }
}

/// gcc x86-64 `uint32_t = double` conversion (cvttsd2si to 64 bit, low half).
fn c_double_to_u32(v: f64) -> u32 {
    const LIMIT: f64 = -(i64::MIN as f64);
    if v.is_nan() || !(-LIMIT..LIMIT).contains(&v) {
        0
    } else {
        (v as i64) as u32
    }
}

/// `ResolveTree` from classify.cc.
pub fn resolve_tree(hits: &[(u32, u64)], tax: &Taxonomy, total_minimizers: u64, confidence: f64) -> u32 {
    if hits.is_empty() {
        return 0;
    }
    let required = c_double_to_u32((confidence * total_minimizers as f64).ceil());
    if hits.len() == 1 {
        let (t, c) = hits[0];
        return if (c as u32) >= required { t } else { 0 };
    }
    let mut max_taxon = 0u32;
    let mut max_score = 0u32;
    for &(t, c) in hits {
        let mut score = c as u32;
        for &(t2, c2) in hits {
            if t2 != t && tax.is_a_ancestor_of_b(t2, t) {
                score = score.wrapping_add(c2 as u32);
            }
        }
        if score > max_score {
            max_score = score;
            max_taxon = t;
        } else if score == max_score {
            max_taxon = tax.lca(max_taxon, t);
        }
    }
    if required == 0 {
        return max_taxon;
    }
    max_score = hits.iter().find(|e| e.0 == max_taxon).map(|e| e.1 as u32).unwrap_or(0);
    while max_taxon != 0 && max_score < required {
        max_score = 0;
        for &(t, c) in hits {
            if tax.is_a_ancestor_of_b(max_taxon, t) {
                max_score = max_score.wrapping_add(c as u32);
            }
        }
        if max_score >= required {
            return max_taxon;
        }
        max_taxon = tax.parents[max_taxon as usize];
    }
    max_taxon
}

/// Decide the call for one fragment (classify.cc tail).
pub fn call_fragment(f: &FragRuns, runs: &[Run], opts: &ClassifyOpts, tax: &Taxonomy, counts: &mut Vec<(u32, u64)>) -> u32 {
    let r = &runs[f.start..f.start + f.len];
    if r.len() == 1 {
        let x = r[0];
        if x.code == 0 || x.code >= T_AMBIG || f.hit_groups < opts.min_hit_groups {
            return 0;
        }
        let mut total = x.count as u64;
        if opts.paired {
            total = total.wrapping_sub(1);
        }
        if opts.translated {
            total = total.wrapping_sub(if opts.paired { 4 } else { 2 });
        }
        let required = c_double_to_u32((opts.confidence * total as f64).ceil());
        return if x.count >= required { x.code } else { 0 };
    }
    hit_counts(r, counts);
    let mut total: u64 = r.iter().map(|x| x.count as u64).sum();
    if opts.paired {
        total = total.wrapping_sub(1);
    }
    if opts.translated {
        total = total.wrapping_sub(if opts.paired { 4 } else { 2 });
    }
    let mut call = resolve_tree(counts, tax, total, opts.confidence);
    if call != 0 && f.hit_groups < opts.min_hit_groups {
        call = 0;
    }
    call
}

/// `TrimPairInfo`
pub fn trim_pair_info(id: &[u8]) -> &[u8] {
    let n = id.len();
    if n <= 2 {
        return id;
    }
    if id[n - 2] == b'/' && (id[n - 1] == b'1' || id[n - 1] == b'2') {
        return &id[..n - 2];
    }
    id
}

/// `AddHitlistString` over runs (a marker run prints the marker once).
pub fn add_hitlist(out: &mut Vec<u8>, runs: &[Run], tax: &Taxonomy) {
    let n = runs.len();
    for (i, r) in runs.iter().enumerate() {
        let last_one = i + 1 == n;
        match r.code {
            T_MATE | T_FRAME => {
                out.extend_from_slice(if r.code == T_MATE { b"|:|" } else { b"-:-" });
                if !last_one {
                    out.push(b' ');
                }
            }
            T_AMBIG => {
                out.extend_from_slice(b"A:");
                push_u64(out, r.count as u64);
                out.push(b' ');
            }
            code => {
                push_u64(out, tax.nodes[code as usize].external_id);
                out.push(b':');
                push_u64(out, r.count as u64);
                if !last_one {
                    out.push(b' ');
                }
            }
        }
    }
}

/// One line of standard Kraken output.
#[allow(clippy::too_many_arguments)]
pub fn format_kraken_line(
    out: &mut Vec<u8>,
    call: u32,
    id: &[u8],
    len1: usize,
    len2: Option<usize>,
    runs: &[Run],
    opts: &ClassifyOpts,
    tax: &Taxonomy,
) {
    out.extend_from_slice(if call != 0 { b"C\t" } else { b"U\t" });
    if opts.paired {
        out.extend_from_slice(trim_pair_info(id));
    } else {
        out.extend_from_slice(id);
    }
    out.push(b'\t');
    let ext = tax.nodes[call as usize].external_id;
    if opts.print_names {
        if call != 0 {
            out.extend_from_slice(tax.name(call as usize));
        } else {
            out.extend_from_slice(b"unclassified");
        }
        out.extend_from_slice(b" (taxid ");
        push_u64(out, ext);
        out.push(b')');
    } else {
        push_u64(out, ext);
    }
    out.push(b'\t');
    push_u64(out, len1 as u64);
    if let Some(l2) = len2 {
        out.push(b'|');
        push_u64(out, l2 as u64);
    }
    out.push(b'\t');
    if opts.quick {
        push_u64(out, call as u64);
        out.extend_from_slice(b":Q");
    } else if runs.is_empty() {
        out.extend_from_slice(b"0:0");
    } else {
        add_hitlist(out, runs, tax);
    }
    out.push(b'\n');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hitlist_matches_upstream_shape() {
        // taxa [AMBIG x2, 0 x3, MATE, AMBIG] -> "A:2 0:3 |:| A:1 "
        let tax = Taxonomy {
            nodes: vec![Default::default(); 2],
            name_data: vec![],
            rank_data: vec![],
            parents: vec![0, 0],
        };
        let runs = [Run { code: T_AMBIG, count: 2 }, Run { code: 0, count: 3 }, Run { code: T_MATE, count: 1 }, Run { code: T_AMBIG, count: 1 }];
        let mut o = Vec::new();
        add_hitlist(&mut o, &runs, &tax);
        assert_eq!(o, b"A:2 0:3 |:| A:1 ");
        let mut o = Vec::new();
        add_hitlist(&mut o, &[Run { code: 0, count: 4 }, Run { code: T_MATE, count: 1 }], &tax);
        assert_eq!(o, b"0:4 |:|");
    }
}
