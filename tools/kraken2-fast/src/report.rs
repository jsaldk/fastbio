//! Kraken-style and MPA-style reports (reports.cc). Children are ordered with
//! a faithful port of libstdc++ `std::sort` (introsort + final insertion
//! sort), because the upstream comparator ties are resolved by that exact
//! algorithm and are visible in the output.

use crate::db::Taxonomy;
use crate::util::{c_format_f64, push_u64};
use std::collections::HashMap;

/// Port of libstdc++ `std::sort(first, last, comp)`.
pub fn std_sort<T: Copy, F: Fn(&T, &T) -> bool>(v: &mut [T], comp: &F) {
    let n = v.len();
    if n > 1 {
        let depth = 2 * (usize::BITS - 1 - n.leading_zeros()) as usize;
        introsort_loop(v, 0, n, depth, comp);
        final_insertion_sort(v, 0, n, comp);
    }
}

const S_THRESHOLD: usize = 16;

fn introsort_loop<T: Copy, F: Fn(&T, &T) -> bool>(v: &mut [T], first: usize, mut last: usize, mut depth: usize, comp: &F) {
    while last - first > S_THRESHOLD {
        if depth == 0 {
            heap_sort(v, first, last, comp);
            return;
        }
        depth -= 1;
        let cut = unguarded_partition_pivot(v, first, last, comp);
        introsort_loop(v, cut, last, depth, comp);
        last = cut;
    }
}

fn move_median_to_first<T: Copy, F: Fn(&T, &T) -> bool>(v: &mut [T], result: usize, a: usize, b: usize, c: usize, comp: &F) {
    if comp(&v[a], &v[b]) {
        if comp(&v[b], &v[c]) {
            v.swap(result, b);
        } else if comp(&v[a], &v[c]) {
            v.swap(result, c);
        } else {
            v.swap(result, a);
        }
    } else if comp(&v[a], &v[c]) {
        v.swap(result, a);
    } else if comp(&v[b], &v[c]) {
        v.swap(result, c);
    } else {
        v.swap(result, b);
    }
}

fn unguarded_partition<T: Copy, F: Fn(&T, &T) -> bool>(v: &mut [T], mut first: usize, mut last: usize, pivot: usize, comp: &F) -> usize {
    loop {
        while comp(&v[first], &v[pivot]) {
            first += 1;
        }
        last -= 1;
        while comp(&v[pivot], &v[last]) {
            last -= 1;
        }
        if first >= last {
            return first;
        }
        v.swap(first, last);
        first += 1;
    }
}

fn unguarded_partition_pivot<T: Copy, F: Fn(&T, &T) -> bool>(v: &mut [T], first: usize, last: usize, comp: &F) -> usize {
    let mid = first + (last - first) / 2;
    move_median_to_first(v, first, first + 1, mid, last - 1, comp);
    unguarded_partition(v, first + 1, last, first, comp)
}

fn unguarded_linear_insert<T: Copy, F: Fn(&T, &T) -> bool>(v: &mut [T], mut last: usize, comp: &F) {
    let val = v[last];
    let mut next = last - 1;
    while comp(&val, &v[next]) {
        v[last] = v[next];
        last = next;
        next -= 1;
    }
    v[last] = val;
}

fn insertion_sort<T: Copy, F: Fn(&T, &T) -> bool>(v: &mut [T], first: usize, last: usize, comp: &F) {
    if first == last {
        return;
    }
    for i in first + 1..last {
        if comp(&v[i], &v[first]) {
            let val = v[i];
            v.copy_within(first..i, first + 1);
            v[first] = val;
        } else {
            unguarded_linear_insert(v, i, comp);
        }
    }
}

fn final_insertion_sort<T: Copy, F: Fn(&T, &T) -> bool>(v: &mut [T], first: usize, last: usize, comp: &F) {
    if last - first > S_THRESHOLD {
        insertion_sort(v, first, first + S_THRESHOLD, comp);
        for i in first + S_THRESHOLD..last {
            unguarded_linear_insert(v, i, comp);
        }
    } else {
        insertion_sort(v, first, last, comp);
    }
}

fn push_heap<T: Copy, F: Fn(&T, &T) -> bool>(v: &mut [T], first: usize, mut hole: usize, top: usize, value: T, comp: &F) {
    let mut parent = hole.wrapping_sub(1) / 2;
    while hole > top && comp(&v[first + parent], &value) {
        v[first + hole] = v[first + parent];
        hole = parent;
        parent = hole.wrapping_sub(1) / 2;
    }
    v[first + hole] = value;
}

fn adjust_heap<T: Copy, F: Fn(&T, &T) -> bool>(v: &mut [T], first: usize, mut hole: usize, len: usize, value: T, comp: &F) {
    let top = hole;
    let mut second = hole;
    while second < len.saturating_sub(1) / 2 {
        second = 2 * (second + 1);
        if comp(&v[first + second], &v[first + second - 1]) {
            second -= 1;
        }
        v[first + hole] = v[first + second];
        hole = second;
    }
    if len & 1 == 0 && len >= 2 && second == (len - 2) / 2 {
        second = 2 * (second + 1);
        v[first + hole] = v[first + second - 1];
        hole = second - 1;
    }
    push_heap(v, first, hole, top, value, comp);
}

fn heap_sort<T: Copy, F: Fn(&T, &T) -> bool>(v: &mut [T], first: usize, last: usize, comp: &F) {
    // __partial_sort(first, last, last): __heap_select == __make_heap, then __sort_heap
    let len = last - first;
    if len >= 2 {
        let mut parent = (len - 2) / 2;
        loop {
            let value = v[first + parent];
            adjust_heap(v, first, parent, len, value, comp);
            if parent == 0 {
                break;
            }
            parent -= 1;
        }
    }
    let mut end = last;
    while end - first > 1 {
        end -= 1;
        let value = v[end];
        v[end] = v[first];
        adjust_heap(v, first, 0, end - first, value, comp);
    }
}

fn clade_counts(tax: &Taxonomy, call_counts: &HashMap<u32, u64>) -> Vec<u64> {
    let mut clade = vec![0u64; tax.nodes.len()];
    for (&t, &c) in call_counts {
        let mut t = t as usize;
        while t != 0 {
            clade[t] += c;
            t = tax.parents[t] as usize;
        }
    }
    clade
}

fn sorted_children(tax: &Taxonomy, id: usize, clade: &[u64]) -> Vec<u32> {
    let node = &tax.nodes[id];
    let mut ch: Vec<u32> = (0..node.child_count).map(|i| (node.first_child + i) as u32).collect();
    std_sort(&mut ch, &|a: &u32, b: &u32| clade[*a as usize] > clade[*b as usize]);
    ch
}

fn rank_code(rank: &[u8], upper: bool) -> Option<u8> {
    let c = match rank {
        b"superkingdom" => b'd',
        b"kingdom" => b'k',
        b"phylum" => b'p',
        b"class" => b'c',
        b"order" => b'o',
        b"family" => b'f',
        b"genus" => b'g',
        b"species" => b's',
        _ => return None,
    };
    Some(if upper { c.to_ascii_uppercase() } else { c })
}

#[allow(clippy::too_many_arguments)]
fn kraken_line(out: &mut Vec<u8>, total: u64, clade: u64, call: u64, rank: &[u8], taxid: u32, name: &[u8], depth: usize) {
    let pct = 100.0 * clade as f64 / std::hint::black_box(total as f64);
    out.extend_from_slice(&c_format_f64(b"%6.2f", pct));
    out.push(b'\t');
    push_u64(out, clade);
    out.push(b'\t');
    push_u64(out, call);
    out.push(b'\t');
    out.extend_from_slice(rank);
    out.push(b'\t');
    push_u64(out, taxid as u64);
    out.push(b'\t');
    for _ in 0..depth {
        out.extend_from_slice(b"  ");
    }
    out.extend_from_slice(name);
    out.push(b'\n');
}

pub fn kraken_report(
    tax: &Taxonomy,
    call_counts: &HashMap<u32, u64>,
    total_seqs: u64,
    total_unclassified: u64,
    report_zeros: bool,
) -> Vec<u8> {
    let clade = clade_counts(tax, call_counts);
    let mut out = Vec::new();
    if total_unclassified != 0 || report_zeros {
        kraken_line(&mut out, total_seqs, total_unclassified, total_unclassified, b"U", 0, b"unclassified", 0);
    }
    if tax.nodes.len() <= 1 {
        return out;
    }
    // explicit DFS stack: (taxid, rank_code, rank_depth, depth)
    let mut stack: Vec<(u32, u8, i64, usize)> = vec![(1, b'R', -1, 0)];
    while let Some((id, mut code, mut rdepth, depth)) = stack.pop() {
        let idu = id as usize;
        if !report_zeros && clade[idu] == 0 {
            continue;
        }
        match rank_code(tax.rank(idu), true) {
            Some(c) => {
                code = c;
                rdepth = 0;
            }
            None => rdepth += 1,
        }
        let mut rank_str = vec![code];
        if rdepth != 0 {
            rank_str.extend_from_slice(rdepth.to_string().as_bytes());
        }
        let call = call_counts.get(&id).copied().unwrap_or(0);
        kraken_line(&mut out, total_seqs, clade[idu], call, &rank_str, tax.nodes[idu].external_id as u32, tax.name(idu), depth);
        let ch = sorted_children(tax, idu, &clade);
        for &c in ch.iter().rev() {
            stack.push((c, code, rdepth, depth + 1));
        }
    }
    out
}

pub fn mpa_report(tax: &Taxonomy, call_counts: &HashMap<u32, u64>, report_zeros: bool) -> Vec<u8> {
    let clade = clade_counts(tax, call_counts);
    let mut out = Vec::new();
    if tax.nodes.len() <= 1 {
        return out;
    }
    let mut names: Vec<Vec<u8>> = Vec::new();
    mpa_dfs(1, tax, &clade, report_zeros, &mut names, &mut out);
    out
}

fn mpa_dfs(id: usize, tax: &Taxonomy, clade: &[u64], zeros: bool, names: &mut Vec<Vec<u8>>, out: &mut Vec<u8>) {
    if !zeros && clade[id] == 0 {
        return;
    }
    let code = rank_code(tax.rank(id), false);
    if let Some(c) = code {
        let mut name = vec![c, b'_', b'_'];
        name.extend_from_slice(tax.name(id));
        names.push(name);
        for (i, n) in names.iter().enumerate() {
            if i > 0 {
                out.push(b'|');
            }
            out.extend_from_slice(n);
        }
        out.push(b'\t');
        push_u64(out, clade[id]);
        out.push(b'\n');
    }
    for c in sorted_children(tax, id, clade) {
        mpa_dfs(c as usize, tax, clade, zeros, names, out);
    }
    if code.is_some() {
        names.pop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn std_sort_sorts_and_is_deterministic() {
        let mut x = 88172645463325252u64;
        for n in [0usize, 1, 2, 3, 15, 16, 17, 33, 100, 1000, 5000] {
            let mut v: Vec<(u64, usize)> = (0..n)
                .map(|i| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x % 7, i)
                })
                .collect();
            std_sort(&mut v, &|a: &(u64, usize), b: &(u64, usize)| a.0 > b.0);
            assert!(v.windows(2).all(|w| w[0].0 >= w[1].0));
            let mut ids: Vec<usize> = v.iter().map(|e| e.1).collect();
            ids.sort();
            assert_eq!(ids, (0..n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn heap_path_sorts() {
        let mut v: Vec<u32> = (0..200).map(|i| (i * 7919) % 53).collect();
        heap_sort(&mut v, 0, 200, &|a: &u32, b: &u32| a > b);
        // heap sort with comp(a,b)=a>b yields ascending by comp => descending
        assert!(v.windows(2).all(|w| w[0] >= w[1]));
    }

    #[test]
    fn small_tie_order_matches_libstdcxx() {
        // Reference produced by g++ std::sort on (count, id) pairs with
        // comparator a.count > b.count; ids encode the input order.
        let mut v: Vec<(u32, u32)> = vec![(0, 0), (2, 1), (0, 2), (2, 3), (1, 4), (0, 5)];
        std_sort(&mut v, &|a: &(u32, u32), b: &(u32, u32)| a.0 > b.0);
        assert_eq!(v, vec![(2, 1), (2, 3), (1, 4), (0, 0), (0, 2), (0, 5)]);
    }
}
