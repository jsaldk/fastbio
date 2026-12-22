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
