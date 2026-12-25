//! Threaded classification pipeline: one reader thread loads upstream-shaped
//! blocks/batches, N workers parse + classify + format, and the calling
//! thread writes results in input order. All hand-offs are blocking channels
//! (no spinning), so oversubscribed cgroups (`taskset -c 0 --threads 8`) are
//! safe.

use crate::classify::{call_fragment, format_kraken_line, ClassifyOpts, CpuEngine, FragRuns, Run, Workspace};
use crate::db::{CompactHashTable, Taxonomy};
use crate::gpu::GpuEngine;
use crate::reader::{parse_block, BatchLoader, Block, Format, InStream, ParsedBlock, Record};
use crate::scanner::ScanParams;
use crate::util::{die_code, die_tool, push_u64, EX_DATAERR};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::Write;
use std::sync::mpsc::{sync_channel, Receiver, TrySendError};
use std::sync::Mutex;

const BLOCK_SIZE: usize = 3 * 1024 * 1024;
const FRAGMENTS_PER_BATCH: usize = 10000;

#[derive(Clone, Debug, Default)]
pub struct OutputNames {
    pub kraken: Option<String>,
    pub classified: Option<String>,
    pub unclassified: Option<String>,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Stats {
    pub sequences: u64,
    pub bases: u64,
    pub classified: u64,
}

pub struct Ctx<'a> {
    pub opts: &'a ClassifyOpts,
    pub params: &'a ScanParams,
    pub hash: &'a CompactHashTable,
    pub tax: &'a Taxonomy,
    pub gpu: Option<&'a GpuEngine>,
    pub threads: usize,
    pub single_file_pairs: bool,
    pub names: &'a OutputNames,
}

fn take_block(b: &mut Block) -> Block {
    std::mem::replace(b, Block::empty())
}

/// One unit of upstream input: a block (unpaired) or a pair of batches.
struct Chunk {
    text1: Block,
    fmt1: Format,
    text2: Option<(Block, Format)>,
}

struct Job {
    id: u64,
    chunks: Vec<Chunk>,
}

#[derive(Default)]
struct Done {
    id: u64,
    kraken: Vec<u8>,
    c1: Vec<u8>,
    c2: Vec<u8>,
    u1: Vec<u8>,
    u2: Vec<u8>,
    stats: Stats,
    calls: Vec<(u32, u64)>,
}

pub struct Outputs {
    initialized: bool,
    kraken: Option<Box<dyn Write>>,
    c1: Option<File>,
    c2: Option<File>,
    u1: Option<File>,
    u2: Option<File>,
}

impl Default for Outputs {
    fn default() -> Self {
        Self::new()
    }
}

fn create(path: &str) -> File {
    File::create(path).unwrap_or_else(|e| die_tool(73, &format!("unable to open {}: {}", path, e)))
}

fn split_paired_name(name: &str) -> (String, String) {
    let parts: Vec<&str> = name.splitn(3, '#').collect();
    if parts.len() < 2 {
        die_code(EX_DATAERR, &format!("Paired filename format missing # character: {}", name));
    }
    if parts.len() > 2 {
        die_code(EX_DATAERR, &format!("Paired filename format has >1 # character: {}", name));
    }
    (format!("{}_1{}", parts[0], parts[1]), format!("{}_2{}", parts[0], parts[1]))
}

impl Outputs {
    pub fn new() -> Outputs {
        Outputs { initialized: false, kraken: Some(Box::new(stdout_raw())), c1: None, c2: None, u1: None, u2: None }
    }

    fn init(&mut self, names: &OutputNames, paired: bool) {
        if self.initialized {
            return;
        }
        if let Some(c) = &names.classified {
            if paired {
                let (a, b) = split_paired_name(c);
                self.c1 = Some(create(&a));
                self.c2 = Some(create(&b));
            } else {
                self.c1 = Some(create(c));
            }
        }
        if let Some(u) = &names.unclassified {
            if paired {
                let (a, b) = split_paired_name(u);
                self.u1 = Some(create(&a));
                self.u2 = Some(create(&b));
            } else {
                self.u1 = Some(create(u));
            }
        }
        if let Some(k) = &names.kraken {
            if k == "-" {
                self.kraken = None;
            } else {
                self.kraken = Some(Box::new(create(k)));
            }
        }
        self.initialized = true;
    }

    fn write(&mut self, d: &Done) {
        fn put<W: Write + ?Sized>(w: &mut W, b: &[u8]) {
            if !b.is_empty() {
                if let Err(e) = w.write_all(b) {
                    if e.kind() == std::io::ErrorKind::BrokenPipe {
                        std::process::exit(141);
                    }
                    die_tool(74, &format!("write error: {}", e));
                }
            }
        }
        if let Some(k) = self.kraken.as_mut() {
            put(k.as_mut(), &d.kraken);
        }
        if let Some(f) = self.c1.as_mut() {
            put(f, &d.c1);
        }
        if let Some(f) = self.c2.as_mut() {
            put(f, &d.c2);
        }
        if let Some(f) = self.u1.as_mut() {
            put(f, &d.u1);
        }
        if let Some(f) = self.u2.as_mut() {
            put(f, &d.u2);
        }
    }

    pub fn flush(&mut self) {
        if let Some(k) = self.kraken.as_mut() {
            let _ = k.flush();
        }
    }
}

/// Unbuffered handle on fd 1 (we write whole blocks).
fn stdout_raw() -> File {
    use std::os::unix::io::FromRawFd;
    let fd = unsafe { libc::dup(1) };
    if fd < 0 {
        die_tool(74, "unable to access stdout");
    }
    unsafe { File::from_raw_fd(fd) }
}

/// The input of one `ProcessFiles` call.
pub enum Input {
    Single(InStream),
    Pair(InStream, InStream),
}

pub struct RunTotals {
    pub stats: Stats,
    pub calls: HashMap<u32, u64>,
}

/// Process one input (upstream `ProcessFiles`) and write its results.
pub fn process_input(ctx: &Ctx, input: Input, outputs: &mut Outputs, totals: &mut RunTotals, next_id: &mut u64) {
    let paired = ctx.opts.paired;
    let threads = ctx.threads.max(1);
    let chunks_per_job = match ctx.gpu {
        Some(g) => g.chunks_per_job(),
        None => 1,
    };
    let (job_tx, job_rx) = sync_channel::<Job>(threads * 2);
    let (done_tx, done_rx) = sync_channel::<Done>(threads * 2);
    // spent block buffers go back to the reader (no fresh page faults per block)
    let (recycle_tx, recycle_rx) = std::sync::mpsc::channel::<Vec<u8>>();
    // spent Done output buffers go back to workers (no repeated mmap/faults)
    let (done_recycle_tx, done_recycle_rx) = std::sync::mpsc::channel::<Done>();
    let done_recycle_rx = Mutex::new(done_recycle_rx);
    let job_rx = Mutex::new(job_rx);
    let first_id = *next_id;
    let single_file_pairs = ctx.single_file_pairs;

    std::thread::scope(|s| {
        // reader
        let reader = s.spawn(move || {
            let mut id = first_id;
            let mut l1 = BatchLoader::new();
            let mut l2 = BatchLoader::new();
            let mut input = input;
            let mut pending: Vec<Chunk> = Vec::new();
            loop {
                let t = crate::prof::start();
                let chunk = match &mut input {
                    Input::Single(ins) => {
                        if !paired {
                            l1.load_block(ins, BLOCK_SIZE, recycle_rx.try_recv().unwrap_or_default())
                                .map(|t| Chunk { text1: t, fmt1: l1.format.unwrap(), text2: None })
                        } else {
                            let _ = single_file_pairs;
                            let mut frags = FRAGMENTS_PER_BATCH * 2;
                            if frags % 2 == 1 {
                                frags += 1;
                            }
                            l1.load_batch(ins, frags, recycle_rx.try_recv().unwrap_or_default()).map(|t| Chunk { text1: t, fmt1: l1.format.unwrap(), text2: None })
                        }
                    }
                    Input::Pair(a, b) => match l1.load_batch(a, FRAGMENTS_PER_BATCH, recycle_rx.try_recv().unwrap_or_default()) {
                        None => None,
                        Some(t1) => l2.load_batch(b, FRAGMENTS_PER_BATCH, recycle_rx.try_recv().unwrap_or_default()).map(|t2| Chunk {
                            text1: t1,
                            fmt1: l1.format.unwrap(),
                            text2: Some((t2, l2.format.unwrap())),
                        }),
                    },
                };
                t.stop(crate::prof::READ);
                match chunk {
                    Some(c) => {
                        pending.push(c);
                        if pending.len() >= chunks_per_job {
                            let job = Job { id, chunks: std::mem::take(&mut pending) };
                            // Workers busy (queue full): copy mapped blocks here
                            // instead of idling; starved workers get bare spans.
                            let job = match job_tx.try_send(job) {
                                Ok(()) => None,
                                Err(TrySendError::Full(mut job)) => {
                                    let t = crate::prof::start();
                                    for c in &mut job.chunks {
                                        c.text1 = take_block(&mut c.text1).into_owned(recycle_rx.try_recv().unwrap_or_default());
                                        if let Some((b, _)) = c.text2.as_mut() {
                                            *b = take_block(b).into_owned(recycle_rx.try_recv().unwrap_or_default());
                                        }
                                    }
                                    t.stop(crate::prof::READ);
                                    Some(job)
                                }
                                Err(TrySendError::Disconnected(_)) => return id,
                            };
                            if let Some(job) = job {
                                if job_tx.send(job).is_err() {
                                    return id;
                                }
                            }
                            id += 1;
                        }
                    }
                    None => break,
                }
            }
            if !pending.is_empty() {
                let _ = job_tx.send(Job { id, chunks: pending });
                id += 1;
            }
            id
        });

        // workers
        for _ in 0..threads {
            let done_tx = done_tx.clone();
            let job_rx = &job_rx;
            let recycle_tx = recycle_tx.clone();
            let done_recycle_rx = &done_recycle_rx;
            s.spawn(move || {
                let mut w = Worker::new(ctx, recycle_tx);
                loop {
                    let job = { job_rx.lock().unwrap().recv() };
                    let Ok(job) = job else { break };
                    let mut d = done_recycle_rx.lock().unwrap().try_recv().unwrap_or_default();
                    d.kraken.clear();
                    d.c1.clear();
                    d.c2.clear();
                    d.u1.clear();
                    d.u2.clear();
                    d.calls.clear();
                    d.stats = Stats::default();
                    w.process_into(job, &mut d);
                    if done_tx.send(d).is_err() {
                        break;
                    }
                }
            });
        }
        drop(done_tx);
        drop(recycle_tx);

        // ordered writer (this thread)
        write_in_order(ctx, done_rx, done_recycle_tx, outputs, totals, first_id);
        *next_id = reader.join().unwrap();
    });
}

fn write_in_order(
    ctx: &Ctx,
    rx: Receiver<Done>,
    done_recycle_tx: std::sync::mpsc::Sender<Done>,
    outputs: &mut Outputs,
    totals: &mut RunTotals,
    first_id: u64,
) {
    let mut pending: BTreeMap<u64, Done> = BTreeMap::new();
    let mut next = first_id;
    let tty = unsafe { libc::isatty(2) } == 1;
    for d in rx {
        totals.stats.sequences += d.stats.sequences;
        totals.stats.bases += d.stats.bases;
        totals.stats.classified += d.stats.classified;
        if tty {
            eprint!("\rProcessed {} sequences ({} bp) ...", totals.stats.sequences, totals.stats.bases);
        }
        pending.insert(d.id, d);
        while let Some(d) = pending.remove(&next) {
            outputs.init(ctx.names, ctx.opts.paired);
            for &(t, c) in &d.calls {
                *totals.calls.entry(t).or_insert(0) += c;
            }
            let t = crate::prof::start();
            outputs.write(&d);
            t.stop(crate::prof::WRITE);
            let _ = done_recycle_tx.send(d);
            next += 1;
        }
    }
    debug_assert!(pending.is_empty());
}

struct Worker<'a> {
    ctx: &'a Ctx<'a>,
    ws: Workspace,
    runs: Vec<Run>,
    fruns: Vec<FragRuns>,
    counts: Vec<(u32, u64)>,
    /// dense per-taxon call counts + the taxa touched in this job
    call_dense: Vec<u64>,
    call_touched: Vec<u32>,
    recycle: std::sync::mpsc::Sender<Vec<u8>>,
    /// buffers for materialising mapped blocks (stay with this worker)
    free: Vec<Vec<u8>>,
}

fn mask_low_quality(pb: &mut ParsedBlock, r: &Record, min_q: i32) {
    if pb.format != Format::Fastq {
        return;
    }
    let sl = (r.seq.1 - r.seq.0) as usize;
    let ql = (r.qual.1 - r.qual.0) as usize;
    if sl != ql {
        die_code(
            EX_DATAERR,
            &format!(
                "{}: Sequence length ({}) != Quality string length ({})",
                String::from_utf8_lossy(pb.id(r)),
                sl,
                ql
            ),
        );
    }
    let (qs, ss) = (r.qual.0 as usize, r.seq.0 as usize);
    for i in 0..sl {
        // upstream compares a (signed) char: bytes >= 0x80 are negative
        if (pb.text[qs + i] as i8 as i32 - b'!' as i32) < min_q {
            pb.arena[ss + i] = b'x';
        }
    }
}

fn seq_to_string(out: &mut Vec<u8>, pb: &ParsedBlock, r: &Record, suffix: &[u8]) {
    out.extend_from_slice(pb.header(r));
    out.extend_from_slice(suffix);
    out.push(b'\n');
    out.extend_from_slice(pb.seq(r));
    if pb.format == Format::Fastq {
        out.extend_from_slice(b"\n+\n");
        out.extend_from_slice(pb.qual(r));
    }
    out.push(b'\n');
}

impl<'a> Worker<'a> {
    fn new(ctx: &'a Ctx<'a>, recycle: std::sync::mpsc::Sender<Vec<u8>>) -> Self {
        Worker {
            ctx,
            ws: Workspace::default(),
            runs: Vec::new(),
            fruns: Vec::new(),
            counts: Vec::new(),
            call_dense: vec![0; ctx.tax.nodes.len().max(1)],
            call_touched: Vec::new(),
            recycle,
            free: Vec::new(),
        }
    }

    /// Block bytes; mapped blocks are copied here, in parallel across workers.
    fn text(&mut self, b: Block) -> Vec<u8> {
        if b.is_mapped() {
            let buf = self.free.pop().unwrap_or_default();
            b.into_text(buf)
        } else {
            b.into_text(Vec::new())
        }
    }

    fn process_into(&mut self, job: Job, d: &mut Done) {
        let ctx = self.ctx;
        let opts = ctx.opts;
        d.id = job.id;
        let t = crate::prof::start();
        // Parse every chunk and pair up fragments the upstream way.
        let mut blocks: Vec<(ParsedBlock, Option<ParsedBlock>, usize)> = Vec::with_capacity(job.chunks.len());
        let mut mapped = Vec::with_capacity(job.chunks.len());
        for c in job.chunks {
            mapped.push(c.text1.is_mapped());
            let t1 = self.text(c.text1);
            let mut p1 = parse_block(t1, c.fmt1, usize::MAX);
            let mut p2 = c.text2.map(|(t, f)| parse_block(self.text(t), f, usize::MAX));
            let nfrag = match &p2 {
                Some(p2) => p1.records.len().min(p2.records.len()),
                None if opts.paired => p1.records.len() / 2,
                None => p1.records.len(),
            };
            if opts.min_quality > 0 {
                let n1 = if opts.paired && p2.is_none() { nfrag * 2 } else { nfrag };
                for i in 0..n1 {
                    let r = p1.records[i];
                    mask_low_quality(&mut p1, &r, opts.min_quality);
                }
                if let Some(p2) = p2.as_mut() {
                    for i in 0..nfrag {
                        let r = p2.records[i];
                        mask_low_quality(p2, &r, opts.min_quality);
                    }
                }
            }
            blocks.push((p1, p2, nfrag));
        }

        t.stop(crate::prof::PARSE);
        // k-mer stage
        self.runs.clear();
        self.fruns.clear();
        {
            let mut frags: Vec<(&[u8], Option<&[u8]>)> = Vec::new();
            for (p1, p2, nfrag) in &blocks {
                for i in 0..*nfrag {
                    let (a, b) = mates(p1, p2.as_ref(), i, opts.paired);
                    frags.push((a, b));
                }
            }
            let cpu = CpuEngine { hash: ctx.hash, params: ctx.params, opts };
            match ctx.gpu {
                Some(g) => g.run(&frags, &cpu, &mut self.ws, &mut self.runs, &mut self.fruns),
                None => cpu.run(&frags, &mut self.ws, &mut self.runs, &mut self.fruns),
            }
        }

        // post-processing + formatting
        let t = crate::prof::start();
        let mut fi = 0usize;
        let mut suffix = Vec::with_capacity(32);
        for (p1, p2, nfrag) in &blocks {
            for i in 0..*nfrag {
                let ft = self.fruns[fi];
                fi += 1;
                let call = call_fragment(&ft, &self.runs, opts, ctx.tax, &mut self.counts);
                let (r1, r2) = records(p1, p2.as_ref(), i, opts.paired);
                let b1: &ParsedBlock = p1;
                let b2: &ParsedBlock = p2.as_ref().unwrap_or(p1);
                let len1 = (r1.seq.1 - r1.seq.0) as usize;
                let len2 = r2.map(|r| (r.seq.1 - r.seq.0) as usize);
                d.stats.sequences += 1;
                d.stats.bases += (len1 + len2.unwrap_or(0)) as u64;
                if call != 0 {
                    d.stats.classified += 1;
                }
                let slot = &mut self.call_dense[call as usize];
                if *slot == 0 {
                    self.call_touched.push(call);
                }
                *slot += 1;
                format_kraken_line(
                    &mut d.kraken,
                    call,
                    b1.id(&r1),
                    len1,
                    len2,
                    &self.runs[ft.start..ft.start + ft.len],
                    opts,
                    ctx.tax,
                );
                let want_c = ctx.names.classified.is_some();
                let want_u = ctx.names.unclassified.is_some();
                if call != 0 && want_c {
                    suffix.clear();
                    suffix.extend_from_slice(b" kraken:taxid|");
                    push_u64(&mut suffix, ctx.tax.nodes[call as usize].external_id);
                    seq_to_string(&mut d.c1, b1, &r1, &suffix);
                    if let Some(r2) = r2 {
                        seq_to_string(&mut d.c2, b2, &r2, &suffix);
                    }
                } else if call == 0 && want_u {
                    seq_to_string(&mut d.u1, b1, &r1, b"");
                    if let Some(r2) = r2 {
                        seq_to_string(&mut d.u2, b2, &r2, b"");
                    }
                }
            }
        }
        for &t in &self.call_touched {
            d.calls.push((t, std::mem::take(&mut self.call_dense[t as usize])));
        }
        self.call_touched.clear();
        for ((p1, p2, _), m) in blocks.into_iter().zip(mapped) {
            for text in std::iter::once(p1.text).chain(p2.map(|p| p.text)) {
                if m {
                    if self.free.len() < 8 {
                        self.free.push(text);
                    }
                } else {
                    let _ = self.recycle.send(text);
                }
            }
        }
        t.stop(crate::prof::POST);
    }
}

#[inline]
fn records(p1: &ParsedBlock, p2: Option<&ParsedBlock>, i: usize, paired: bool) -> (Record, Option<Record>) {
    match (p2, paired) {
        (Some(p2), _) => (p1.records[i], Some(p2.records[i])),
        (None, true) => (p1.records[2 * i], Some(p1.records[2 * i + 1])),
        (None, false) => (p1.records[i], None),
    }
}

#[inline]
fn mates<'b>(p1: &'b ParsedBlock, p2: Option<&'b ParsedBlock>, i: usize, paired: bool) -> (&'b [u8], Option<&'b [u8]>) {
    let (r1, r2) = records(p1, p2, i, paired);
    let s1 = p1.seq(&r1);
    let s2 = r2.map(|r| p2.unwrap_or(p1).seq(&r));
    (s1, s2)
}


