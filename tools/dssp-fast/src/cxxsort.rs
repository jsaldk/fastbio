//! Faithful port of libstdc++'s `std::sort` (introsort + final insertion
//! sort, GCC 4.x .. 13). DSSP 2.0.4 sorts its beta bridges with `std::sort`
//! using a comparator with ties (same chain, same first residue), so the
//! order of equal elements -- and therefore ladder merging and ladder
//! letters -- depends on this exact algorithm.

const THRESHOLD: usize = 16;

fn lg(n: usize) -> usize {
    (usize::BITS - 1 - n.leading_zeros()) as usize
}

pub fn sort<T, F: Fn(&T, &T) -> bool>(v: &mut [T], less: &F) {
    let n = v.len();
    if n == 0 {
        return;
    }
    introsort_loop(v, 0, n, lg(n) * 2, less);
    final_insertion_sort(v, 0, n, less);
}

fn introsort_loop<T, F: Fn(&T, &T) -> bool>(v: &mut [T], first: usize, mut last: usize, mut depth: usize, less: &F) {
    while last - first > THRESHOLD {
        if depth == 0 {
            partial_sort(v, first, last, last, less);
            return;
        }
        depth -= 1;
        let cut = unguarded_partition_pivot(v, first, last, less);
        introsort_loop(v, cut, last, depth, less);
        last = cut;
    }
}

fn move_median_to_first<T, F: Fn(&T, &T) -> bool>(v: &mut [T], result: usize, a: usize, b: usize, c: usize, less: &F) {
    if less(&v[a], &v[b]) {
        if less(&v[b], &v[c]) {
            v.swap(result, b);
        } else if less(&v[a], &v[c]) {
            v.swap(result, c);
        } else {
            v.swap(result, a);
        }
    } else if less(&v[a], &v[c]) {
        v.swap(result, a);
    } else if less(&v[b], &v[c]) {
        v.swap(result, c);
    } else {
        v.swap(result, b);
    }
}

fn unguarded_partition<T, F: Fn(&T, &T) -> bool>(v: &mut [T], mut first: usize, mut last: usize, pivot: usize, less: &F) -> usize {
    loop {
        while less(&v[first], &v[pivot]) {
            first += 1;
        }
        last -= 1;
        while less(&v[pivot], &v[last]) {
            last -= 1;
        }
        if first >= last {
            return first;
        }
        v.swap(first, last);
        first += 1;
    }
}

fn unguarded_partition_pivot<T, F: Fn(&T, &T) -> bool>(v: &mut [T], first: usize, last: usize, less: &F) -> usize {
    let mid = first + (last - first) / 2;
    move_median_to_first(v, first, first + 1, mid, last - 1, less);
    unguarded_partition(v, first + 1, last, first, less)
}

/// insertion of v[last] into the sorted prefix (no lower bound check)
fn unguarded_linear_insert<T, F: Fn(&T, &T) -> bool>(v: &mut [T], mut last: usize, less: &F) {
    // rotate instead of moving out a value: same final permutation
    let mut next = last - 1;
    while less(&v[last], &v[next]) {
        v.swap(last, next);
        last = next;
        next -= 1;
    }
}

fn insertion_sort<T, F: Fn(&T, &T) -> bool>(v: &mut [T], first: usize, last: usize, less: &F) {
    if first == last {
        return;
    }
    for i in first + 1..last {
        if less(&v[i], &v[first]) {
            v[first..=i].rotate_right(1);
        } else {
            unguarded_linear_insert(v, i, less);
        }
    }
}

fn final_insertion_sort<T, F: Fn(&T, &T) -> bool>(v: &mut [T], first: usize, last: usize, less: &F) {
    if last - first > THRESHOLD {
        insertion_sort(v, first, first + THRESHOLD, less);
        for i in first + THRESHOLD..last {
            unguarded_linear_insert(v, i, less);
        }
    } else {
        insertion_sort(v, first, last, less);
    }
}

// ---- heap helpers (stl_heap.h), used by the depth-limit fallback ----

/// Heap operations work on an index permutation "hole" model; to keep the
/// exact element moves of libstdc++ we emulate value moves with an Option
/// slot for the held value.
fn push_heap<T, F: Fn(&T, &T) -> bool>(v: &mut [T], first: usize, mut hole: usize, top: usize, value: T, less: &F) -> T
where
    T: Clone,
{
    let mut parent = if hole > 0 { (hole - 1) / 2 } else { 0 };
    while hole > top && less(&v[first + parent], &value) {
        v[first + hole] = v[first + parent].clone();
        hole = parent;
        parent = if hole > 0 { (hole - 1) / 2 } else { 0 };
    }
    std::mem::replace(&mut v[first + hole], value)
}

fn adjust_heap<T: Clone, F: Fn(&T, &T) -> bool>(v: &mut [T], first: usize, mut hole: usize, len: usize, value: T, less: &F) {
    let top = hole;
    let mut second = hole;
    while len >= 1 && second < (len - 1) / 2 {
        second = 2 * (second + 1);
        if less(&v[first + second], &v[first + second - 1]) {
            second -= 1;
        }
        v[first + hole] = v[first + second].clone();
        hole = second;
    }
    if len & 1 == 0 && len >= 2 && second == (len - 2) / 2 {
        second = 2 * (second + 1);
        v[first + hole] = v[first + second - 1].clone();
        hole = second - 1;
    }
    push_heap(v, first, hole, top, value, less);
}

fn make_heap<T: Clone, F: Fn(&T, &T) -> bool>(v: &mut [T], first: usize, last: usize, less: &F) {
    let len = last - first;
    if len < 2 {
        return;
    }
    let mut parent = (len - 2) / 2;
    loop {
        let value = v[first + parent].clone();
        adjust_heap(v, first, parent, len, value, less);
        if parent == 0 {
            return;
        }
        parent -= 1;
    }
}

fn pop_heap<T: Clone, F: Fn(&T, &T) -> bool>(v: &mut [T], first: usize, last: usize, result: usize, less: &F) {
    let value = v[result].clone();
    v[result] = v[first].clone();
    adjust_heap(v, first, 0, last - first, value, less);
}

fn partial_sort<T, F: Fn(&T, &T) -> bool>(v: &mut [T], first: usize, middle: usize, last: usize, less: &F) {
    // operate on an index permutation so T need not be Clone
    let n = last - first;
    let mut idx: Vec<usize> = (0..n).collect();
    let mid = middle - first;
    {
        let lessi = |a: &usize, b: &usize| less(&v[first + *a], &v[first + *b]);
        make_heap(&mut idx, 0, mid, &lessi);
        for i in mid..n {
            if lessi(&idx[i], &idx[0]) {
                pop_heap(&mut idx, 0, mid, i, &lessi);
            }
        }
        let mut l = mid;
        while l > 1 {
            l -= 1;
            pop_heap(&mut idx, 0, l, l, &lessi);
        }
    }
    apply_permutation(&mut v[first..last], &idx);
}

fn apply_permutation<T>(v: &mut [T], idx: &[usize]) {
    // new[k] = old[idx[k]]
    let n = v.len();
    let mut done = vec![false; n];
    for start in 0..n {
        if done[start] || idx[start] == start {
            done[start] = true;
            continue;
        }
        let mut k = start;
        loop {
            done[k] = true;
            let src = idx[k];
            if src == start {
                break;
            }
            v.swap(k, src);
            // after swap, position src holds old[k]... track via cycle walk
            k = src;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorts_like_a_sort() {
        let mut s: u64 = 7;
        for n in [0usize, 1, 2, 5, 16, 17, 40, 300, 5000] {
            let mut v: Vec<(u32, u32)> = (0..n as u32)
                .map(|k| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    ((s % 7) as u32, k)
                })
                .collect();
            sort(&mut v, &|a: &(u32, u32), b: &(u32, u32)| a.0 < b.0);
            assert!(v.windows(2).all(|w| w[0].0 <= w[1].0));
            let mut ks: Vec<u32> = v.iter().map(|x| x.1).collect();
            ks.sort();
            assert_eq!(ks, (0..n as u32).collect::<Vec<_>>());
        }
    }

    #[test]
    fn heap_fallback_permutation() {
        let mut v: Vec<u32> = (0..100).rev().collect();
        let n = v.len();
        partial_sort(&mut v, 0, n, n, &|a: &u32, b: &u32| a < b);
        assert_eq!(v, (0..100).collect::<Vec<_>>());
    }
}
