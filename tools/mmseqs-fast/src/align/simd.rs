//! Runtime-dispatched striped SW kernels (`csrc/sw_avx512.c` and `csrc/sw_avx2.c`).
//! Upstream semantics fix lane counts at 32 (u8) / 16 (i16). Reuses reversed striped
//! profiles across hits sharing the same `(query_gen, q_end, word)`.

use super::sw::{fill_striped_byte, fill_striped_word, PassKernel, QueryProfile, SwEnd, LANES_BYTE, LANES_WORD};

#[repr(C)]
#[derive(Clone, Copy)]
struct CEnd {
    score: i32,
    db_end: i32,
    q_end: i32,
}

extern "C" {
    fn mmsf_sw_byte_avx2(db: *const u8, db_len: i32, rev: i32, prof: *const u8, qlen: i32, go: i32, ge: i32, bias: i32, terminate: i32, ws: *mut u8) -> CEnd;
    fn mmsf_sw_word_avx2(db: *const u8, db_len: i32, rev: i32, prof: *const i16, qlen: i32, go: i32, ge: i32, terminate: i32, ws: *mut u8) -> CEnd;
    fn mmsf_sw_word_rev_avx2(db: *const u8, db_len: i32, prof: *const i16, qlen: i32, go: i32, ge: i32, terminate: i32, ws: *mut u8) -> CEnd;
    fn mmsf_sw_word2_avx2(
        db0: *const u8,
        db_len0: i32,
        prof0: *const i16,
        qlen0: i32,
        db1: *const u8,
        db_len1: i32,
        prof1: *const i16,
        qlen1: i32,
        go: i32,
        ge: i32,
        ws: *mut u8,
        out0: *mut CEnd,
        out1: *mut CEnd,
    );
    fn mmsf_sw_word2_rev_avx2(
        db0: *const u8,
        db_len0: i32,
        term0: i32,
        prof0: *const i16,
        qlen0: i32,
        db1: *const u8,
        db_len1: i32,
        term1: i32,
        prof1: *const i16,
        qlen1: i32,
        go: i32,
        ge: i32,
        ws: *mut u8,
        out0: *mut CEnd,
        out1: *mut CEnd,
    );
    fn mmsf_sw_byte_avx512(db: *const u8, db_len: i32, rev: i32, prof: *const u8, qlen: i32, go: i32, ge: i32, bias: i32, terminate: i32, ws: *mut u8) -> CEnd;
    fn mmsf_sw_word_avx512(db: *const u8, db_len: i32, rev: i32, prof: *const i16, qlen: i32, go: i32, ge: i32, terminate: i32, ws: *mut u8) -> CEnd;
}

pub fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn has_avx512() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512dq")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct A64([u8; 64]);

pub struct SimdKernel {
    avx512: bool,
    ws: Vec<A64>,
    rev_byte: Vec<u8>,
    rev_word: Vec<i16>,
    rev_word1: Vec<i16>,
    rev_byte_key: (u64, usize),
    rev_word_key: (u64, usize),
    rev_word1_key: (u64, usize),
}

impl SimdKernel {
    pub fn new() -> SimdKernel {
        assert!(available(), "AVX2 is required for the SIMD alignment kernel");
        SimdKernel {
            avx512: has_avx512(),
            ws: Vec::new(),
            rev_byte: Vec::new(),
            rev_word: Vec::new(),
            rev_word1: Vec::new(),
            rev_byte_key: (0, usize::MAX),
            rev_word_key: (0, usize::MAX),
            rev_word1_key: (0, usize::MAX),
        }
    }

    fn ws(&mut self, qlen: usize, lanes: usize) -> *mut u8 {
        let bytes = 4 * qlen.div_ceil(lanes).max(1) * 32;
        let n = bytes.div_ceil(64);
        if self.ws.len() < n {
            self.ws.resize(n, A64([0; 64]));
        }
        self.ws.as_mut_ptr() as *mut u8
    }

    fn ws2(&mut self, qlen: usize, lanes: usize) -> *mut u8 {
        let bytes = 8 * qlen.div_ceil(lanes).max(1) * 32;
        let n = bytes.div_ceil(64);
        if self.ws.len() < n {
            self.ws.resize(n, A64([0; 64]));
        }
        self.ws.as_mut_ptr() as *mut u8
    }

    #[inline]
    fn check_gaps(go: i32, ge: i32) {
        assert!((0..=255).contains(&go) && (0..=255).contains(&ge) && go >= ge, "unsupported gap costs {go}/{ge}");
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_byte(&self, db: *const u8, db_len: i32, rev: i32, prof: *const u8, qlen: i32, go: i32, ge: i32, bias: i32, terminate: i32, ws: *mut u8) -> CEnd {
        if self.avx512 {
            mmsf_sw_byte_avx512(db, db_len, rev, prof, qlen, go, ge, bias, terminate, ws)
        } else {
            mmsf_sw_byte_avx2(db, db_len, rev, prof, qlen, go, ge, bias, terminate, ws)
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_word(&self, db: *const u8, db_len: i32, rev: i32, prof: *const i16, qlen: i32, go: i32, ge: i32, terminate: i32, ws: *mut u8) -> CEnd {
        if self.avx512 {
            mmsf_sw_word_avx512(db, db_len, rev, prof, qlen, go, ge, terminate, ws)
        } else if rev != 0 && terminate > 0 {
            mmsf_sw_word_rev_avx2(db, db_len, prof, qlen, go, ge, terminate, ws)
        } else {
            mmsf_sw_word_avx2(db, db_len, rev, prof, qlen, go, ge, terminate, ws)
        }
    }
}

impl Default for SimdKernel {
    fn default() -> Self {
        Self::new()
    }
}

fn end(c: CEnd) -> SwEnd {
    SwEnd { score: c.score, db_end: c.db_end, q_end: c.q_end }
}

impl PassKernel for SimdKernel {
    fn fwd_byte(&mut self, qp: &mut QueryProfile, db: &[u8], go: i32, ge: i32) -> Option<SwEnd> {
        Self::check_gaps(go, ge);
        qp.ensure_prof_byte();
        let ws = self.ws(qp.qlen, LANES_BYTE);
        let r = unsafe { self.run_byte(db.as_ptr(), db.len() as i32, 0, qp.prof_byte.as_ptr(), qp.qlen as i32, go, ge, qp.bias as i32, -1, ws) };
        if r.score < 0 {
            None
        } else {
            Some(end(r))
        }
    }

    fn fwd_word(&mut self, qp: &mut QueryProfile, db: &[u8], go: i32, ge: i32) -> SwEnd {
        Self::check_gaps(go, ge);
        qp.ensure_prof_word();
        let ws = self.ws(qp.qlen, LANES_WORD);
        end(unsafe { self.run_word(db.as_ptr(), db.len() as i32, 0, qp.prof_word.as_ptr(), qp.qlen as i32, go, ge, -1, ws) })
    }

    fn fwd_word2(&mut self, qp: &mut QueryProfile, db0: &[u8], db1: &[u8], go: i32, ge: i32) -> (SwEnd, SwEnd) {
        if self.avx512 {
            return (self.fwd_word(qp, db0, go, ge), self.fwd_word(qp, db1, go, ge));
        }
        Self::check_gaps(go, ge);
        qp.ensure_prof_word();
        let ws = self.ws2(qp.qlen, LANES_WORD);
        let mut o0 = CEnd { score: 0, db_end: 0, q_end: 0 };
        let mut o1 = CEnd { score: 0, db_end: 0, q_end: 0 };
        unsafe {
            mmsf_sw_word2_avx2(
                db0.as_ptr(),
                db0.len() as i32,
                qp.prof_word.as_ptr(),
                qp.qlen as i32,
                db1.as_ptr(),
                db1.len() as i32,
                qp.prof_word.as_ptr(),
                qp.qlen as i32,
                go,
                ge,
                ws,
                &mut o0,
                &mut o1,
            );
        }
        (end(o0), end(o1))
    }

    fn fwd_word2_indep(&mut self, qp0: &mut QueryProfile, db0: &[u8], qp1: &mut QueryProfile, db1: &[u8], go: i32, ge: i32) -> (SwEnd, SwEnd) {
        if self.avx512 || qp0.qlen.div_ceil(LANES_WORD) != qp1.qlen.div_ceil(LANES_WORD) {
            return (self.fwd_word(qp0, db0, go, ge), self.fwd_word(qp1, db1, go, ge));
        }
        Self::check_gaps(go, ge);
        qp0.ensure_prof_word();
        qp1.ensure_prof_word();
        let ws = self.ws2(qp0.qlen.max(qp1.qlen), LANES_WORD);
        let mut o0 = CEnd { score: 0, db_end: 0, q_end: 0 };
        let mut o1 = CEnd { score: 0, db_end: 0, q_end: 0 };
        unsafe {
            mmsf_sw_word2_avx2(
                db0.as_ptr(),
                db0.len() as i32,
                qp0.prof_word.as_ptr(),
                qp0.qlen as i32,
                db1.as_ptr(),
                db1.len() as i32,
                qp1.prof_word.as_ptr(),
                qp1.qlen as i32,
                go,
                ge,
                ws,
                &mut o0,
                &mut o1,
            );
        }
        (end(o0), end(o1))
    }

    fn rev_word2(
        &mut self,
        qp: &mut QueryProfile,
        db0: &[u8],
        db_end0: usize,
        term0: i32,
        db1: &[u8],
        db_end1: usize,
        term1: i32,
        q_end: usize,
        go: i32,
        ge: i32,
    ) -> (SwEnd, SwEnd) {
        if self.avx512 {
            return (
                self.rev(qp, db0, q_end, db_end0, true, go, ge, term0),
                self.rev(qp, db1, q_end, db_end1, true, go, ge, term1),
            );
        }
        Self::check_gaps(go, ge);
        let ql = q_end + 1;
        let key = (qp.gen, q_end);
        if self.rev_word_key != key {
            fill_striped_word(&qp.seq[..ql], &qp.cb[..ql], &qp.mat, true, &mut self.rev_word);
            self.rev_word_key = key;
        }
        let ws = self.ws2(ql, LANES_WORD);
        let mut o0 = CEnd { score: 0, db_end: 0, q_end: 0 };
        let mut o1 = CEnd { score: 0, db_end: 0, q_end: 0 };
        unsafe {
            mmsf_sw_word2_rev_avx2(
                db0.as_ptr(),
                db_end0 as i32 + 1,
                term0,
                self.rev_word.as_ptr(),
                ql as i32,
                db1.as_ptr(),
                db_end1 as i32 + 1,
                term1,
                self.rev_word.as_ptr(),
                ql as i32,
                go,
                ge,
                ws,
                &mut o0,
                &mut o1,
            );
        }
        (end(o0), end(o1))
    }

    fn rev_word2_indep(
        &mut self,
        qp0: &mut QueryProfile,
        db0: &[u8],
        db_end0: usize,
        term0: i32,
        q_end0: usize,
        qp1: &mut QueryProfile,
        db1: &[u8],
        db_end1: usize,
        term1: i32,
        q_end1: usize,
        go: i32,
        ge: i32,
    ) -> (SwEnd, SwEnd) {
        let ql0 = q_end0 + 1;
        let ql1 = q_end1 + 1;
        if self.avx512 || ql0.div_ceil(LANES_WORD) != ql1.div_ceil(LANES_WORD) {
            return (
                self.rev(qp0, db0, q_end0, db_end0, true, go, ge, term0),
                self.rev(qp1, db1, q_end1, db_end1, true, go, ge, term1),
            );
        }
        Self::check_gaps(go, ge);
        let key0 = (qp0.gen, q_end0);
        if self.rev_word_key != key0 {
            fill_striped_word(&qp0.seq[..ql0], &qp0.cb[..ql0], &qp0.mat, true, &mut self.rev_word);
            self.rev_word_key = key0;
        }
        let key1 = (qp1.gen, q_end1);
        if self.rev_word1_key != key1 {
            fill_striped_word(&qp1.seq[..ql1], &qp1.cb[..ql1], &qp1.mat, true, &mut self.rev_word1);
            self.rev_word1_key = key1;
        }
        let ws = self.ws2(ql0.max(ql1), LANES_WORD);
        let mut o0 = CEnd { score: 0, db_end: 0, q_end: 0 };
        let mut o1 = CEnd { score: 0, db_end: 0, q_end: 0 };
        unsafe {
            mmsf_sw_word2_rev_avx2(
                db0.as_ptr(),
                db_end0 as i32 + 1,
                term0,
                self.rev_word.as_ptr(),
                ql0 as i32,
                db1.as_ptr(),
                db_end1 as i32 + 1,
                term1,
                self.rev_word1.as_ptr(),
                ql1 as i32,
                go,
                ge,
                ws,
                &mut o0,
                &mut o1,
            );
        }
        (end(o0), end(o1))
    }

    fn rev(&mut self, qp: &mut QueryProfile, db: &[u8], q_end: usize, db_end: usize, word: bool, go: i32, ge: i32, terminate: i32) -> SwEnd {
        Self::check_gaps(go, ge);
        let ql = q_end + 1;
        let key = (qp.gen, q_end);
        if word {
            if self.rev_word_key != key {
                fill_striped_word(&qp.seq[..ql], &qp.cb[..ql], &qp.mat, true, &mut self.rev_word);
                self.rev_word_key = key;
            }
            let ws = self.ws(ql, LANES_WORD);
            end(unsafe { self.run_word(db.as_ptr(), db_end as i32 + 1, 1, self.rev_word.as_ptr(), ql as i32, go, ge, terminate, ws) })
        } else {
            if self.rev_byte_key != key {
                fill_striped_byte(&qp.seq[..ql], &qp.cb[..ql], &qp.mat, qp.bias, true, &mut self.rev_byte);
                self.rev_byte_key = key;
            }
            let ws = self.ws(ql, LANES_BYTE);
            let r = unsafe { self.run_byte(db.as_ptr(), db_end as i32 + 1, 1, self.rev_byte.as_ptr(), ql as i32, go, ge, qp.bias as i32, terminate, ws) };
            assert!(r.score >= 0, "byte overflow in reverse pass");
            end(r)
        }
    }
}
