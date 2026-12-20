//! Small helpers that must reproduce upstream behaviour bit-for-bit:
//! `hash_64`, `lrand48`, and klib's (unstable) introsort, whose tie order
//! leaks into the output and therefore has to be ported exactly.

use std::time::Instant;

#[inline]
pub fn hash_64(mut key: u64) -> u64 {
    key = key.wrapping_add(!(key << 32));
    key ^= key >> 22;
    key = key.wrapping_add(!(key << 13));
    key ^= key >> 8;
    key = key.wrapping_add(key << 3);
    key ^= key >> 15;
    key = key.wrapping_add(!(key << 27));
    key ^= key >> 31;
    key
}

/// POSIX drand48 family generator (used by `bwa index` to fill ambiguous bases).
pub struct Lrand48 {
    x: u64,
}

impl Lrand48 {
    pub fn new(seed: u32) -> Self {
        Lrand48 { x: ((seed as u64) << 16) | 0x330E }
    }
    #[inline]
    pub fn next(&mut self) -> u32 {
        self.x = (self.x.wrapping_mul(0x5DEECE66D).wrapping_add(0xB)) & ((1u64 << 48) - 1);
        (self.x >> 17) as u32
    }
}

extern "C" {
    fn erfc(x: f64) -> f64;
}

#[inline]
pub fn c_erfc(x: f64) -> f64 {
    unsafe { erfc(x) }
}

pub fn realtime() -> f64 {
    use std::sync::OnceLock;
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

pub fn cputime() -> f64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    ru.ru_utime.tv_sec as f64
        + 1e-6 * ru.ru_utime.tv_usec as f64
        + ru.ru_stime.tv_sec as f64
        + 1e-6 * ru.ru_stime.tv_usec as f64
}

// ---------------------------------------------------------------------------
// klib ksort.h introsort (exact port; NOT stable, tie order matters for parity)
// ---------------------------------------------------------------------------

#[inline]
fn insertsort<T: Copy, F: Fn(&T, &T) -> bool>(a: &mut [T], lt: &F) {
    for i in 1..a.len() {
        let mut j = i;
        while j > 0 && lt(&a[j], &a[j - 1]) {
            a.swap(j, j - 1);
            j -= 1;
        }
    }
}

fn combsort<T: Copy, F: Fn(&T, &T) -> bool>(a: &mut [T], lt: &F) {
    const SHRINK: f64 = 1.2473309501039786540366528676643;
    let n = a.len();
    let mut gap = n;
    loop {
        if gap > 2 {
            gap = (gap as f64 / SHRINK) as usize;
            if gap == 9 || gap == 10 {
                gap = 11;
            }
        }
        let mut do_swap = false;
        let mut i = 0usize;
        while i + gap < n {
            let j = i + gap;
            if lt(&a[j], &a[i]) {
                a.swap(i, j);
                do_swap = true;
            }
            i += 1;
        }
        if !(do_swap || gap > 2) {
            break;
        }
    }
    if gap != 1 {
        insertsort(a, lt);
    }
}

pub fn introsort<T: Copy, F: Fn(&T, &T) -> bool>(a: &mut [T], lt: F) {
    let n = a.len();
    if n < 1 {
        return;
    }
    if n == 2 {
        if lt(&a[1], &a[0]) {
            a.swap(0, 1);
        }
        return;
    }
    let mut d: i32 = 2;
    while (1usize << d) < n {
        d += 1;
    }
    let mut stack: Vec<(usize, usize, i32)> = Vec::with_capacity(16);
    let mut s = 0usize;
    let mut t = n - 1;
    d <<= 1;
    loop {
        if s < t {
            d -= 1;
            if d == 0 {
                combsort(&mut a[s..=t], &lt);
                t = s;
                continue;
            }
            let mut i = s;
            let mut j = t;
            let mut k = i + ((j - i) >> 1) + 1;
            if lt(&a[k], &a[i]) {
                if lt(&a[k], &a[j]) {
                    k = j;
                }
            } else {
                k = if lt(&a[j], &a[i]) { i } else { j };
            }
            let rp = a[k];
            if k != t {
                a.swap(k, t);
            }
            loop {
                loop {
                    i += 1;
                    if !lt(&a[i], &rp) {
                        break;
                    }
                }
                loop {
                    j -= 1;
                    if !(i <= j && lt(&rp, &a[j])) {
                        break;
                    }
                }
                if j <= i {
                    break;
                }
                a.swap(i, j);
            }
            a.swap(i, t);
            if i - s > t - i {
                if i - s > 16 {
                    stack.push((s, i - 1, d));
                }
                s = if t - i > 16 { i + 1 } else { t };
            } else {
                if t - i > 16 {
                    stack.push((i + 1, t, d));
                }
                t = if i - s > 16 { i - 1 } else { s };
            }
        } else {
            match stack.pop() {
                Some((l, r, dd)) => {
                    s = l;
                    t = r;
                    d = dd;
                }
                None => {
                    insertsort(a, &lt);
                    return;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// klib kbtree.h (exact port for the chain tree; duplicate keys allowed, and
// which duplicate kb_intervalp returns depends on the node layout).
// key_t = mem_chain_t (40 bytes), KB_DEFAULT_SIZE = 512  =>  t = 5.
// ---------------------------------------------------------------------------

const KB_T: usize = 5;
const KB_N: usize = 2 * KB_T - 1;

#[derive(Clone, Copy, Default)]
pub struct KbKey {
    pub pos: i64,
    pub idx: u32,
}

#[derive(Clone)]
struct KbNode {
    internal: bool,
    n: usize,
    keys: [KbKey; KB_N],
    ptr: [u32; KB_N + 1],
}

impl KbNode {
    fn new(internal: bool) -> Self {
        KbNode { internal, n: 0, keys: [KbKey::default(); KB_N], ptr: [0; KB_N + 1] }
    }
}

pub struct KbTree {
    nodes: Vec<KbNode>,
    root: u32,
    pub n_keys: usize,
}

#[inline]
fn kcmp(a: i64, b: i64) -> i32 {
    ((b < a) as i32) - ((a < b) as i32)
}

impl KbTree {
    pub fn new() -> Self {
        KbTree { nodes: vec![KbNode::new(false)], root: 0, n_keys: 0 }
    }
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.nodes.push(KbNode::new(false));
        self.root = 0;
        self.n_keys = 0;
    }

    /// __kb_getp_aux: returns (i, r)
    #[inline]
    fn getp_aux(x: &KbNode, k: i64, r: &mut i32) -> isize {
        if x.n == 0 {
            return -1;
        }
        let (mut begin, mut end) = (0usize, x.n);
        while begin < end {
            let mid = (begin + end) >> 1;
            if kcmp(x.keys[mid].pos, k) < 0 {
                begin = mid + 1;
            } else {
                end = mid;
            }
        }
        if begin == x.n {
            *r = 1;
            return x.n as isize - 1;
        }
        *r = kcmp(k, x.keys[begin].pos);
        let mut b = begin as isize;
        if *r < 0 {
            b -= 1;
        }
        b
    }

    /// kb_intervalp: returns index (into the chain array) of `lower`.
    pub fn lower(&self, k: i64) -> Option<u32> {
        let mut lower = None;
        let mut r = 0i32;
        let mut x = self.root;
        loop {
            let node = &self.nodes[x as usize];
            let i = Self::getp_aux(node, k, &mut r);
            if i >= 0 && r == 0 {
                return Some(node.keys[i as usize].idx);
            }
            if i >= 0 {
                lower = Some(node.keys[i as usize].idx);
            }
            if !node.internal {
                return lower;
            }
            x = node.ptr[(i + 1) as usize];
        }
    }

    fn split(&mut self, x: u32, i: usize, y: u32) {
        let yn = self.nodes[y as usize].clone();
        let mut z = KbNode::new(yn.internal);
        z.n = KB_T - 1;
        z.keys[..KB_T - 1].copy_from_slice(&yn.keys[KB_T..KB_T + KB_T - 1]);
        if yn.internal {
            z.ptr[..KB_T].copy_from_slice(&yn.ptr[KB_T..KB_T + KB_T]);
        }
        let zi = self.nodes.len() as u32;
        self.nodes.push(z);
        self.nodes[y as usize].n = KB_T - 1;
        let mid = yn.keys[KB_T - 1];
        let xn = &mut self.nodes[x as usize];
        let n = xn.n;
        // memmove ptr[i+1 .. i+1+(n-i)] -> ptr[i+2 ..]
        let mut j = n + 1;
        while j > i + 1 {
            xn.ptr[j] = xn.ptr[j - 1];
            j -= 1;
        }
        xn.ptr[i + 1] = zi;
        let mut j = n;
        while j > i {
            xn.keys[j] = xn.keys[j - 1];
            j -= 1;
        }
        xn.keys[i] = mid;
        xn.n += 1;
    }

    fn putp_aux(&mut self, mut x: u32, k: KbKey) {
        loop {
            let mut r = 0;
            if !self.nodes[x as usize].internal {
                let node = &mut self.nodes[x as usize];
                let i = Self::getp_aux(node, k.pos, &mut r);
                let n = node.n as isize;
                if i != n - 1 {
                    let mut j = n as usize;
                    while j as isize > i + 1 {
                        node.keys[j] = node.keys[j - 1];
                        j -= 1;
                    }
                }
                node.keys[(i + 1) as usize] = k;
                node.n += 1;
                return;
            }
            let mut i = (Self::getp_aux(&self.nodes[x as usize], k.pos, &mut r) + 1) as usize;
            let child = self.nodes[x as usize].ptr[i];
            if self.nodes[child as usize].n == 2 * KB_T - 1 {
                self.split(x, i, child);
                if kcmp(k.pos, self.nodes[x as usize].keys[i].pos) > 0 {
                    i += 1;
                }
            }
            x = self.nodes[x as usize].ptr[i];
        }
    }

    pub fn put(&mut self, k: KbKey) {
        self.n_keys += 1;
        let r = self.root;
        if self.nodes[r as usize].n == 2 * KB_T - 1 {
            let mut s = KbNode::new(true);
            s.ptr[0] = r;
            let si = self.nodes.len() as u32;
            self.nodes.push(s);
            self.root = si;
            self.split(si, 0, r);
            self.putp_aux(si, k);
        } else {
            self.putp_aux(r, k);
        }
    }

    /// In-order traversal (chain indices).
    pub fn traverse(&self, out: &mut Vec<u32>) {
        fn rec(t: &KbTree, x: u32, out: &mut Vec<u32>) {
            let node = &t.nodes[x as usize];
            for i in 0..=node.n {
                if node.internal {
                    rec(t, node.ptr[i], out);
                }
                if i < node.n {
                    out.push(node.keys[i].idx);
                }
            }
        }
        rec(self, self.root, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lrand48_matches_glibc() {
        let mut r = Lrand48::new(11);
        let v: Vec<u32> = (0..3).map(|_| r.next()).collect();
        assert_eq!(v, vec![1609868485, 1074594562, 470884846]);
    }

    #[test]
    fn introsort_sorts() {
        let mut v: Vec<u64> = (0..1000u64).map(|i| hash_64(i) % 97).collect();
        introsort(&mut v, |a, b| a < b);
        assert!(v.windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn kbtree_inorder() {
        let mut t = KbTree::new();
        for i in 0..500u32 {
            t.put(KbKey { pos: (hash_64(i as u64) % 1000) as i64, idx: i });
        }
        let mut out = vec![];
        t.traverse(&mut out);
        assert_eq!(out.len(), 500);
        let ps: Vec<i64> = out.iter().map(|&i| (hash_64(i as u64) % 1000) as i64).collect();
        assert!(ps.windows(2).all(|w| w[0] <= w[1]));
    }
}
