use std::ffi::CStr;
use std::os::raw::{c_char, c_int};

pub const BT2_BAND_LANES: usize = 32;
pub const BT2_NEG_INF: i32 = -16000;

pub const BT2_TB_STOP: u8 = 0x00;
pub const BT2_TB_DIAG: u8 = 0x01;
pub const BT2_TB_E: u8 = 0x02;
pub const BT2_TB_F: u8 = 0x03;
pub const BT2_TB_E_EXT: u8 = 0x04;
pub const BT2_TB_F_EXT: u8 = 0x08;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bt2DpResult {
    pub score: i32,
    pub end_row: i32,
    pub end_diag: i32,
}

#[allow(dead_code)]
extern "C" {
    pub fn bt2_simd_level() -> c_int;
    pub fn bt2_simd_level_name() -> *const c_char;

    pub fn bt2_ungapped_score(
        read: *const u8,
        qual_pen: *const u8,
        ref_seq: *const u8,
        len: i32,
        ma: i32,
        np: i32,
        min_score: i32,
        out_mm: *mut i32,
        out_n: *mut i32,
    ) -> i32;

    pub fn bt2_find_16mer_window(
        haystack: *const u8,
        hay_len: i32,
        needle16: *const u8,
        out_pos: *mut i32,
        max_hits: i32,
    ) -> i32;

    pub fn bt2_banded_dp32(
        read: *const u8,
        qual_pen: *const u8,
        read_len: i32,
        ref_win: *const u8,
        ref_win_len: i32,
        band_w: i32,
        valid_d_lo: i32,
        valid_d_hi: i32,
        ma: i32,
        np: i32,
        rdg_open: i32,
        rdg_ext: i32,
        rfg_open: i32,
        rfg_ext: i32,
        gbar: i32,
        is_local: i32,
        tb: *mut u8,
    ) -> Bt2DpResult;

    pub fn bt2_ungapped_score_scalar(
        read: *const u8,
        qual_pen: *const u8,
        ref_seq: *const u8,
        len: i32,
        ma: i32,
        np: i32,
        min_score: i32,
        out_mm: *mut i32,
        out_n: *mut i32,
    ) -> i32;

    pub fn bt2_banded_dp32_scalar(
        read: *const u8,
        qual_pen: *const u8,
        read_len: i32,
        ref_win: *const u8,
        ref_win_len: i32,
        band_w: i32,
        valid_d_lo: i32,
        valid_d_hi: i32,
        ma: i32,
        np: i32,
        rdg_open: i32,
        rdg_ext: i32,
        rfg_open: i32,
        rfg_ext: i32,
        gbar: i32,
        is_local: i32,
        tb: *mut u8,
    ) -> Bt2DpResult;
}

pub fn simd_level_name() -> &'static str {
    unsafe {
        CStr::from_ptr(bt2_simd_level_name())
            .to_str()
            .unwrap_or("scalar")
    }
}

#[inline(always)]
pub fn ungapped_score(
    read: &[u8],
    qual_pen: &[u8],
    ref_slice: &[u8],
    ma: i32,
    np: i32,
    min_score: i32,
) -> (i32, i32, i32) {
    let mut mm = 0i32;
    let mut nc = 0i32;
    let score = unsafe {
        bt2_ungapped_score(
            read.as_ptr(),
            qual_pen.as_ptr(),
            ref_slice.as_ptr(),
            read.len() as i32,
            ma,
            np,
            min_score,
            &mut mm,
            &mut nc,
        )
    };
    (score, mm, nc)
}

#[inline(always)]
pub fn find_16mer_window(haystack: &[u8], needle16: &[u8], out_pos: &mut [i32]) -> usize {
    if haystack.len() < 16 || needle16.len() < 16 || out_pos.is_empty() {
        return 0;
    }
    let n = unsafe {
        bt2_find_16mer_window(
            haystack.as_ptr(),
            haystack.len() as i32,
            needle16.as_ptr(),
            out_pos.as_mut_ptr(),
            out_pos.len() as i32,
        )
    };
    n as usize
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CigarOp {
    pub op: u8, // b'M', b'I', b'D', b'S', b'=', b'X'
    pub len: u32,
}

#[derive(Debug, Clone)]
pub enum CigarBuf {
    Inline { len: u8, ops: [CigarOp; 4] },
    Heap(Vec<CigarOp>),
}

impl CigarBuf {
    #[inline(always)]
    pub fn single(op: CigarOp) -> Self {
        Self::Inline {
            len: 1,
            ops: [op, op, op, op],
        }
    }

    #[inline(always)]
    pub fn new() -> Self {
        Self::Inline {
            len: 0,
            ops: [CigarOp { op: b'M', len: 0 }; 4],
        }
    }

    #[inline(always)]
    pub fn push(&mut self, op: CigarOp) {
        match self {
            Self::Inline { len, ops } => {
                if (*len as usize) < ops.len() {
                    ops[*len as usize] = op;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(8);
                    v.extend_from_slice(&ops[..*len as usize]);
                    v.push(op);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(op),
        }
    }

    #[inline(always)]
    pub fn last_mut(&mut self) -> Option<&mut CigarOp> {
        match self {
            Self::Inline { len, ops } => {
                if *len > 0 {
                    Some(&mut ops[*len as usize - 1])
                } else {
                    None
                }
            }
            Self::Heap(v) => v.last_mut(),
        }
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[CigarOp] {
        match self {
            Self::Inline { len, ops } => &ops[..*len as usize],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

#[derive(Debug, Clone)]
pub enum MdBuf {
    Inline { len: u8, buf: [u8; 23] },
    Heap(Vec<u8>),
}

impl MdBuf {
    #[inline(always)]
    pub fn new() -> Self {
        Self::Inline {
            len: 0,
            buf: [0u8; 23],
        }
    }

    #[inline(always)]
    pub fn push_byte(&mut self, b: u8) {
        match self {
            Self::Inline { len, buf } => {
                if (*len as usize) < buf.len() {
                    buf[*len as usize] = b;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(48);
                    v.extend_from_slice(&buf[..*len as usize]);
                    v.push(b);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(b),
        }
    }

    #[inline(always)]
    pub fn push_u32(&mut self, mut v: u32) {
        if v == 0 {
            self.push_byte(b'0');
            return;
        }
        let mut tmp = [0u8; 10];
        let mut n = 0;
        while v > 0 {
            tmp[n] = b'0' + (v % 10) as u8;
            v /= 10;
            n += 1;
        }
        while n > 0 {
            n -= 1;
            self.push_byte(tmp[n]);
        }
    }

    #[inline(always)]
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Inline { len, buf } => &buf[..*len as usize],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct TracedAlignment {
    pub ref_start: usize, // 0-based offset inside ref_win
    pub ref_consumed: usize,
    pub score: i32,
    pub cigar: CigarBuf,
    pub xm: i32,
    pub xo: i32,
    pub xg: i32,
    pub xn: i32,
    pub nm: i32,
    pub md: MdBuf,
}

const BASE_CHAR: [u8; 6] = [b'A', b'C', b'G', b'T', b'N', b'N'];

/// Ultra-fast zero-alloc TracedAlignment for exact 0-MM / 0-N ungapped hits.
#[inline]
pub fn trace_exact_fast(len: usize, score: i32, xeq: bool) -> TracedAlignment {
    let mut md = MdBuf::new();
    md.push_u32(len as u32);
    TracedAlignment {
        ref_start: 0,
        ref_consumed: len,
        score,
        cigar: CigarBuf::single(CigarOp {
            op: if xeq { b'=' } else { b'M' },
            len: len as u32,
        }),
        xm: 0,
        xo: 0,
        xg: 0,
        xn: 0,
        nm: 0,
        md,
    }
}

/// Build ungapped TracedAlignment (fast path: zero DP, zero traceback buffer, zero heap allocs on common reads).
pub fn trace_ungapped(
    read: &[u8],
    ref_slice: &[u8],
    ref_start: usize,
    score: i32,
    xeq: bool,
) -> TracedAlignment {
    let len = read.len();
    let mut xm = 0i32;
    let mut xn = 0i32;
    let mut md = MdBuf::new();
    let mut run = 0u32;

    for i in 0..len {
        let rb = read[i];
        let fb = ref_slice[i];
        if (rb | fb) >= 4 {
            xn += 1;
            md.push_u32(run);
            md.push_byte(BASE_CHAR[fb.min(4) as usize]);
            run = 0;
        } else if rb == fb {
            run += 1;
        } else {
            xm += 1;
            md.push_u32(run);
            md.push_byte(BASE_CHAR[fb as usize]);
            run = 0;
        }
    }
    md.push_u32(run);

    let mut cigar = CigarBuf::new();
    if !xeq {
        cigar.push(CigarOp {
            op: b'M',
            len: len as u32,
        });
    } else {
        let mut cur_op = 0u8;
        let mut cur_len = 0u32;
        for i in 0..len {
            let op = if (read[i] | ref_slice[i]) < 4 && read[i] == ref_slice[i] {
                b'='
            } else {
                b'X'
            };
            if op == cur_op {
                cur_len += 1;
            } else {
                if cur_len > 0 {
                    cigar.push(CigarOp {
                        op: cur_op,
                        len: cur_len,
                    });
                }
                cur_op = op;
                cur_len = 1;
            }
        }
        if cur_len > 0 {
            cigar.push(CigarOp {
                op: cur_op,
                len: cur_len,
            });
        }
    }

    TracedAlignment {
        ref_start,
        ref_consumed: len,
        score,
        cigar,
        xm,
        xo: 0,
        xg: 0,
        xn,
        nm: xm + xn,
        md,
    }
}

/// Run banded Gotoh DP (fast SIMD path for band_w <= 32, generic scalar fallback for wider --dpad)
/// and optionally produce full traceback (CIGAR, MD, NM, XM, XO, XG, XN).
#[allow(clippy::too_many_arguments)]
pub fn run_banded_dp(
    read: &[u8],
    qual_pen: &[u8],
    ref_win: &[u8],
    band_w: usize,
    valid_d_lo: usize,
    valid_d_hi: usize,
    ma: i32,
    np: i32,
    rdg_open: i32,
    rdg_ext: i32,
    rfg_open: i32,
    rfg_ext: i32,
    gbar: usize,
    is_local: bool,
    need_trace: bool,
    xeq: bool,
    tb_buf: &mut Vec<u8>,
) -> (Bt2DpResult, Option<TracedAlignment>) {
    let read_len = read.len();
    let bw = band_w.min(BT2_BAND_LANES);

    let tb_ptr = if need_trace {
        tb_buf.resize(read_len * BT2_BAND_LANES, 0);
        tb_buf.as_mut_ptr()
    } else {
        std::ptr::null_mut()
    };

    let res = unsafe {
        bt2_banded_dp32(
            read.as_ptr(),
            qual_pen.as_ptr(),
            read_len as i32,
            ref_win.as_ptr(),
            ref_win.len() as i32,
            bw as i32,
            valid_d_lo as i32,
            valid_d_hi as i32,
            ma,
            np,
            rdg_open,
            rdg_ext,
            rfg_open,
            rfg_ext,
            gbar as i32,
            if is_local { 1 } else { 0 },
            tb_ptr,
        )
    };

    if !need_trace || res.end_row < 0 || res.end_diag < 0 || res.score <= BT2_NEG_INF {
        return (res, None);
    }

    let traced = traceback_dp32(read, ref_win, tb_buf, res, is_local, xeq);
    (res, Some(traced))
}

fn traceback_dp32(
    read: &[u8],
    ref_win: &[u8],
    tb: &[u8],
    res: Bt2DpResult,
    is_local: bool,
    xeq: bool,
) -> TracedAlignment {
    let read_len = read.len();
    let mut i = res.end_row;
    let mut d = res.end_diag;

    // Raw operations in reverse order: b'M', b'I', b'D'
    let mut rev_ops: Vec<u8> = Vec::with_capacity(read_len + 16);
    // State: 0 = H, 1 = E (vertical, ins in read), 2 = F (horizontal, del from ref)
    let mut state: u8 = 0;

    while i >= 0 && d >= 0 && (d as usize) < BT2_BAND_LANES {
        let cell = tb[(i as usize) * BT2_BAND_LANES + (d as usize)];
        match state {
            0 => {
                let src = cell & 0x03;
                match src {
                    BT2_TB_STOP if is_local => break,
                    BT2_TB_DIAG => {
                        rev_ops.push(b'M');
                        i -= 1;
                    }
                    BT2_TB_E => {
                        state = 1;
                    }
                    BT2_TB_F => {
                        state = 2;
                    }
                    _ => {
                        // End-to-end fallback
                        rev_ops.push(b'M');
                        i -= 1;
                    }
                }
            }
            1 => {
                // E: consumes read[i] (insertion in read), moves to (i-1, d+1)
                rev_ops.push(b'I');
                if (cell & BT2_TB_E_EXT) == 0 {
                    state = 0;
                }
                i -= 1;
                d += 1;
            }
            2 => {
                // F: consumes ref_win[i+d] (deletion from ref), moves to (i, d-1)
                rev_ops.push(b'D');
                if (cell & BT2_TB_F_EXT) == 0 {
                    state = 0;
                }
                d -= 1;
            }
            _ => break,
        }
    }

    let start_read = (i + 1) as usize;
    let start_ref = ((i + 1) + d) as usize;
    let end_read_excl = (res.end_row + 1) as usize;

    rev_ops.reverse();

    // Compress CIGAR and compute XM, XO, XG, XN, NM, MD in one forward pass
    let mut cigar = CigarBuf::new();
    if start_read > 0 {
        cigar.push(CigarOp {
            op: b'S',
            len: start_read as u32,
        });
    }

    let mut r_pos = start_read;
    let mut f_pos = start_ref;
    let mut xm = 0i32;
    let mut xo = 0i32;
    let mut xg = 0i32;
    let mut xn = 0i32;
    let mut md = MdBuf::new();
    let mut md_match_run = 0u32;
    let mut in_del = false;
    let mut prev_gap: u8 = 0;

    for &op in &rev_ops {
        let cig_op = match op {
            b'M' => {
                in_del = false;
                prev_gap = 0;
                let rb = read[r_pos];
                let fb = ref_win[f_pos];
                r_pos += 1;
                f_pos += 1;
                if (rb | fb) >= 4 {
                    xn += 1;
                    md.push_u32(md_match_run);
                    md.push_byte(BASE_CHAR[fb.min(4) as usize]);
                    md_match_run = 0;
                    if xeq { b'X' } else { b'M' }
                } else if rb == fb {
                    md_match_run += 1;
                    if xeq { b'=' } else { b'M' }
                } else {
                    xm += 1;
                    md.push_u32(md_match_run);
                    md.push_byte(BASE_CHAR[fb as usize]);
                    md_match_run = 0;
                    if xeq { b'X' } else { b'M' }
                }
            }
            b'I' => {
                in_del = false;
                if prev_gap != b'I' {
                    xo += 1;
                    prev_gap = b'I';
                }
                xg += 1;
                r_pos += 1;
                b'I'
            }
            b'D' => {
                if !in_del {
                    md.push_u32(md_match_run);
                    md.push_byte(b'^');
                    md_match_run = 0;
                    in_del = true;
                }
                if prev_gap != b'D' {
                    xo += 1;
                    prev_gap = b'D';
                }
                xg += 1;
                let fb = ref_win[f_pos];
                md.push_byte(BASE_CHAR[fb.min(4) as usize]);
                f_pos += 1;
                b'D'
            }
            _ => b'M',
        };
        if let Some(last) = cigar.last_mut() {
            if last.op == cig_op {
                last.len += 1;
                continue;
            }
        }
        cigar.push(CigarOp { op: cig_op, len: 1 });
    }
    md.push_u32(md_match_run);

    if end_read_excl < read_len {
        cigar.push(CigarOp {
            op: b'S',
            len: (read_len - end_read_excl) as u32,
        });
    }

    TracedAlignment {
        ref_start: start_ref,
        ref_consumed: f_pos - start_ref,
        score: res.score,
        cigar,
        xm,
        xo,
        xg,
        xn,
        nm: xm + xn + xg,
        md,
    }
}
