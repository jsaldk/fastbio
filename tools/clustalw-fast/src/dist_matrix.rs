use std::cell::UnsafeCell;

#[repr(transparent)]
struct SyncF64(UnsafeCell<f64>);

unsafe impl Sync for SyncF64 {}

impl SyncF64 {
    #[inline]
    unsafe fn write(&self, val: f64) {
        *self.0.get() = val;
    }
}

/// Disjoint concurrent writer view into a `SymMatrix`'s backing buffer.
/// Callers must guarantee that each unordered pair `{i, j}` (`1 <= i < j <= num_seqs`)
/// is written at most once across all concurrent threads.
pub struct SymMatrixWriter<'a> {
    num_seqs: usize,
    cells: &'a [SyncF64],
}

impl<'a> SymMatrixWriter<'a> {
    /// Writes to the unique upper/lower-triangle slot for `i != j` (`1..=num_seqs`).
    ///
    /// # Safety
    /// Caller must ensure no other thread concurrently reads or writes the slot for `{i, j}`.
    #[inline]
    pub unsafe fn set_disjoint(&self, i: usize, j: usize, val: f64) {
        debug_assert!(i >= 1 && j >= 1 && i <= self.num_seqs && j <= self.num_seqs && i != j);
        let (a, b) = if i > j { (i - 1, j - 1) } else { (j - 1, i - 1) };
        let idx = ((a * (a + 1)) >> 1) + b;
        self.cells[idx].write(val);
    }
}

#[derive(Clone, Debug)]
pub struct SymMatrix {
    pub num_seqs: usize,
    pub elements: Vec<f64>,
}

impl SymMatrix {
    pub fn new(num_seqs: usize) -> Self {
        let size = ((num_seqs + 1) * (num_seqs + 2)) >> 1;
        Self {
            num_seqs,
            elements: vec![0.0; size],
        }
    }

    pub fn writer(&mut self) -> SymMatrixWriter<'_> {
        let ptr = self.elements.as_mut_ptr() as *const SyncF64;
        let len = self.elements.len();
        // SAFETY: SyncF64 is #[repr(transparent)] over UnsafeCell<f64>, which has the same
        // layout and alignment as f64. `&mut self` guarantees exclusive access for `'a`.
        let cells = unsafe { std::slice::from_raw_parts(ptr, len) };
        SymMatrixWriter {
            num_seqs: self.num_seqs,
            cells,
        }
    }

    #[inline]
    pub fn index(&self, i: usize, j: usize) -> usize {
        if i == 0 || j == 0 {
            return 0;
        }
        let a = i - 1;
        let b = j - 1;
        if a == b {
            (a * (a + 3)) >> 1
        } else if a > b {
            ((a * (a + 1)) >> 1) + b
        } else {
            ((b * (b + 1)) >> 1) + a
        }
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.elements[self.index(i, j)]
    }

    #[inline]
    pub fn set(&mut self, i: usize, j: usize, val: f64) {
        let idx = self.index(i, j);
        self.elements[idx] = val;
    }

    pub fn make_similarity_matrix(&mut self) {
        let n = self.num_seqs;
        for i in 0..n {
            self.set(i + 1, i + 1, 0.0);
            for j in 0..i {
                let v = 100.0 - self.get(i + 1, j + 1) * 100.0;
                self.set(i + 1, j + 1, v);
            }
        }
    }
}
