use crate::fastx::{
    ChunkedStreamReader, PlainFile, RawInput, SliceScanner, StdoutWriter, StreamReader,
};
use crate::parallel::{resolve_threads, split_plain_fastx, BoundedQueue, CloseGuard};
use crate::simd;
use crate::OptParser;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const FLUSH_BATCH: u32 = 65_535;

struct FqchkAccum {
    min_len: usize,
    max_len: usize,
    tot_len: i64,
    n_reads: i64,
    batch: u32,
    b_u16: Vec<u16>,
    q_u16: Vec<u16>,
    b_i64: Vec<i64>,
    q_i64: Vec<i64>,
}

impl FqchkAccum {
    fn new() -> Self {
        Self {
            min_len: i32::MAX as usize,
            max_len: 0,
            tot_len: 0,
            n_reads: 0,
            batch: 0,
            b_u16: Vec::new(),
            q_u16: Vec::new(),
            b_i64: Vec::new(),
            q_i64: Vec::new(),
        }
    }

    #[inline]
    fn ensure_cap(&mut self, len: usize) {
        if len * 5 > self.b_u16.len() {
            let new_pos = len.next_power_of_two().max(256);
            self.b_u16.resize(new_pos * 5, 0);
            self.q_u16.resize(new_pos * 94, 0);
            self.b_i64.resize(new_pos * 5, 0);
            self.q_i64.resize(new_pos * 94, 0);
        }
    }

    fn flush_u16(&mut self) {
        if self.batch == 0 {
            return;
        }
        let m = self.max_len;
        for i in 0..(m * 5) {
            self.b_i64[i] += self.b_u16[i] as i64;
            self.b_u16[i] = 0;
        }
        for i in 0..(m * 94) {
            self.q_i64[i] += self.q_u16[i] as i64;
            self.q_u16[i] = 0;
        }
        self.batch = 0;
    }

    #[inline]
    fn add_record(&mut self, seq: &[u8], qual: &[u8]) {
        if qual.is_empty() {
            return;
        }
        let len = seq.len();
        self.n_reads += 1;
        self.tot_len += len as i64;
        if len < self.min_len {
            self.min_len = len;
        }
        if len > self.max_len {
            self.max_len = len;
            self.ensure_cap(len);
        }
        simd::fqchk_accum_u16(seq, qual, &mut self.b_u16, &mut self.q_u16);
        self.batch += 1;
        if self.batch >= FLUSH_BATCH {
            self.flush_u16();
        }
    }

    fn accum_slice(&mut self, data: &[u8]) {
        let mut scanner = SliceScanner::new(data);
        while let Ok(Some((seq, qual))) = scanner.next_seq_qual() {
            self.add_record(seq, qual);
        }
    }

    fn merge_from(&mut self, mut other: FqchkAccum) {
        other.flush_u16();
        self.flush_u16();
        if other.n_reads == 0 {
            return;
        }
        self.n_reads += other.n_reads;
        self.tot_len += other.tot_len;
        if other.min_len < self.min_len {
            self.min_len = other.min_len;
        }
        if other.max_len > self.max_len {
            self.max_len = other.max_len;
            self.ensure_cap(self.max_len);
        }
        let m = other.max_len;
        for i in 0..(m * 5) {
            self.b_i64[i] += other.b_i64[i];
        }
        for i in 0..(m * 94) {
            self.q_i64[i] += other.q_i64[i];
        }
    }
}

fn emit_fqchk(acc: &mut FqchkAccum, qthres: i32) -> io::Result<()> {
    acc.flush_u16();

    let mut perr = [0.0f64; 94];
    for (k, slot) in perr.iter_mut().enumerate() {
        *slot = 10.0f64.powf(-0.1 * (k as f64));
    }
    perr[0] = 0.5;
    perr[1] = 0.5;
    perr[2] = 0.5;
    perr[3] = 0.5;

    let mut all_b = [0i64; 5];
    let mut all_q = [0i64; 94];
    for i in 0..acc.max_len {
        for (k, slot) in all_b.iter_mut().enumerate() {
            *slot += acc.b_i64[i * 5 + k];
        }
        for (k, slot) in all_q.iter_mut().enumerate() {
            *slot += acc.q_i64[i * 94 + k];
        }
    }
    let mut n_diff_q = 0i32;
    for &cnt in &all_q {
        if cnt > 0 {
            n_diff_q += 1;
        }
    }

    let stdout = io::stdout();
    let mut writer = StdoutWriter::new(stdout.lock());

    let avg_len = (acc.tot_len as f64) / (acc.n_reads as f64);
    let hdr = simd::fmt_fqchk_hdr(acc.min_len as i32, acc.max_len as i32, avg_len, n_diff_q);
    writer.write_all(&hdr)?;

    let mut col_hdr = Vec::with_capacity(512);
    col_hdr.extend_from_slice(b"POS\t#bases\t%A\t%C\t%G\t%T\t%N\tavgQ\terrQ");
    if qthres <= 0 {
        for (k, &cnt) in all_q.iter().enumerate() {
            if cnt > 0 {
                col_hdr.extend_from_slice(format!("\t%Q{}", k).as_bytes());
            }
        }
    } else {
        col_hdr.extend_from_slice(b"\t%low\t%high");
    }
    col_hdr.push(b'\n');
    writer.write_all(&col_hdr)?;

    let write_row = |writer: &mut StdoutWriter<'_>,
                     pos: i32,
                     b: &[i64; 5],
                     q: &[i64; 94]|
     -> io::Result<()> {
        let sum: i64 = b.iter().sum();
        let mut qsum: i64 = 0;
        let mut sum_low: i64 = 0;
        let mut psum: f64 = 0.0;
        for k in 0..94 {
            qsum += q[k] * (k as i64);
            psum += (q[k] as f64) * perr[k];
            if (k as i32) < qthres {
                sum_low += q[k];
            }
        }
        let avg_q = (qsum as f64) / (sum as f64);
        let err_q = -4.343 * ((psum + 1e-6) / (sum as f64 + 1e-6)).ln();
        let row = simd::fmt_fqchk_row(pos, sum, b, avg_q, err_q, qthres, q, &all_q, sum_low);
        writer.write_all(&row)
    };

    write_row(&mut writer, 0, &all_b, &all_q)?;
    for i in 0..acc.max_len {
        let b: [i64; 5] = acc.b_i64[i * 5..i * 5 + 5].try_into().unwrap();
        let q: [i64; 94] = acc.q_i64[i * 94..i * 94 + 94].try_into().unwrap();
        write_row(&mut writer, (i + 1) as i32, &b, &q)?;
    }
    writer.flush()
}

pub fn run(args: &[String], global_threads: usize) -> i32 {
    let mut qthres = 20i32;
    let mut threads = global_threads;

    let mut parser = OptParser::new(args, "q:@:");
    while let Some((c, val)) = parser.next_opt() {
        match c {
            'q' => qthres = val.unwrap().parse().unwrap_or(20),
            '@' => threads = val.unwrap().parse().unwrap_or(0),
            _ => {}
        }
    }

    let pos_args = parser.rest();
    if pos_args.is_empty() {
        eprintln!("Usage: seqtk fqchk [-q {}] <in.fq>", qthres);
        eprintln!("Note: use -q0 to get the distribution of all quality values");
        return 1;
    }

    let path = pos_args[0].as_str();

    let res: io::Result<()> = (|| {
        let mut total = FqchkAccum::new();

        if let Some(pf) = PlainFile::open_if_plain(path)? {
            let eff_t = resolve_threads(threads, Some(pf.len()));
            if eff_t > 1 {
                if let Some(slices) = split_plain_fastx(&pf, 2 * 1024 * 1024)? {
                    let n_workers = eff_t.min(slices.len()).max(1);
                    let next_idx = AtomicUsize::new(0);
                    let locals = std::thread::scope(|scope| {
                        let mut handles = Vec::with_capacity(n_workers);
                        for _ in 0..n_workers {
                            let next_ref = &next_idx;
                            let slices_ref = &slices;
                            let pf_ref = &pf;
                            handles.push(scope.spawn(move || {
                                let mut local = FqchkAccum::new();
                                let mut buf = Vec::new();
                                loop {
                                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                                    if idx >= slices_ref.len() {
                                        break;
                                    }
                                    let (s, e) = slices_ref[idx];
                                    if pf_ref.read_exact_at_vec(s, (e - s) as usize, &mut buf).is_ok() {
                                        local.accum_slice(&buf);
                                    }
                                }
                                local
                            }));
                        }
                        let mut out = Vec::with_capacity(n_workers);
                        for h in handles {
                            if let Ok(local) = h.join() {
                                out.push(local);
                            }
                        }
                        out
                    });
                    for local in locals {
                        total.merge_from(local);
                    }
                    return emit_fqchk(&mut total, qthres);
                }
            }
            let mut reader = StreamReader::open(path)?;
            while let Some((seq, qual)) = reader.next_seq_qual()? {
                total.add_record(seq, qual);
            }
            return emit_fqchk(&mut total, qthres);
        }

        // Streaming (.gz or stdin)
        let eff_t = resolve_threads(threads, None);
        if eff_t > 1 {
            let raw = RawInput::open(path)?;
            let mut chunked = ChunkedStreamReader::from_raw(raw);
            let work_q: BoundedQueue<Vec<u8>> = BoundedQueue::new(eff_t * 2 + 2);
            let abort = Arc::new(AtomicBool::new(false));
            let reader_err: Mutex<Option<io::Error>> = Mutex::new(None);

            let locals = std::thread::scope(|scope| {
                let q_prod = &work_q;
                let abort_p = Arc::clone(&abort);
                let err_ref = &reader_err;
                let prod = scope.spawn(move || {
                    let _guard = CloseGuard::new(q_prod);
                    loop {
                        if abort_p.load(Ordering::Acquire) {
                            break;
                        }
                        match chunked.next_chunk(2 * 1024 * 1024) {
                            Ok(Some(chunk)) => {
                                if q_prod.push(chunk).is_err() {
                                    break;
                                }
                            }
                            Ok(None) => break,
                            Err(e) => {
                                *err_ref.lock().unwrap_or_else(|x| x.into_inner()) = Some(e);
                                abort_p.store(true, Ordering::Release);
                                break;
                            }
                        }
                    }
                });

                let mut handles = Vec::with_capacity(eff_t);
                for _ in 0..eff_t {
                    let q_w = &work_q;
                    handles.push(scope.spawn(move || {
                        let mut local = FqchkAccum::new();
                        while let Some(chunk) = q_w.pop() {
                            local.accum_slice(&chunk);
                        }
                        local
                    }));
                }

                let _ = prod.join();
                work_q.close();
                let mut out = Vec::with_capacity(eff_t);
                for h in handles {
                    if let Ok(local) = h.join() {
                        out.push(local);
                    }
                }
                out
            });

            if let Some(e) = reader_err.into_inner().unwrap_or_else(|x| x.into_inner()) {
                return Err(e);
            }
            for local in locals {
                total.merge_from(local);
            }
            return emit_fqchk(&mut total, qthres);
        }

        let mut reader = StreamReader::open(path)?;
        while let Some((seq, qual)) = reader.next_seq_qual()? {
            total.add_record(seq, qual);
        }
        emit_fqchk(&mut total, qthres)
    })();

    match res {
        Ok(()) => 0,
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => 0,
        Err(e) => {
            eprintln!("[fqchk] I/O error: {}", e);
            1
        }
    }
}
