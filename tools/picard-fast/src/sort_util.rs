use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use rayon::prelude::*;

use crate::bam::{
    unclipped_end_from_cigar_str, unclipped_start_from_cigar_str, BamHeader, BamRecRef,
    BAM_FPAIRED, BAM_FREAD1, BAM_FREAD2, BAM_FREVERSE, BAM_FSECONDARY, BAM_FSUPPLEMENTARY,
    BAM_FUNMAP,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortOrder {
    Coordinate,
    Queryname,
    Unsorted,
    Duplicate,
}

impl SortOrder {
    pub fn parse(s: &str) -> io::Result<Self> {
        if s.eq_ignore_ascii_case("coordinate") {
            Ok(SortOrder::Coordinate)
        } else if s.eq_ignore_ascii_case("queryname") {
            Ok(SortOrder::Queryname)
        } else if s.eq_ignore_ascii_case("unsorted") {
            Ok(SortOrder::Unsorted)
        } else if s.eq_ignore_ascii_case("duplicate") {
            Ok(SortOrder::Duplicate)
        } else {
            Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unsupported SORT_ORDER: '{}'", s),
            ))
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            SortOrder::Coordinate => "coordinate",
            SortOrder::Queryname => "queryname",
            SortOrder::Unsorted => "unsorted",
            SortOrder::Duplicate => "duplicate",
        }
    }
}

/// Picard coordinate sort comparator:
/// Placed records (tid >= 0) first by (tid, pos), then unplaced records (tid < 0) at end,
/// deterministic tiebreak by qname, flag, mtid, mpos, tlen.
#[inline]
pub fn cmp_coordinate(a: &[u8], b: &[u8]) -> Ordering {
    let ra = BamRecRef::from_validated(a);
    let rb = BamRecRef::from_validated(b);
    let ta = if ra.tid() < 0 { i32::MAX } else { ra.tid() };
    let tb = if rb.tid() < 0 { i32::MAX } else { rb.tid() };
    ta.cmp(&tb)
        .then_with(|| ra.pos().cmp(&rb.pos()))
        .then_with(|| ra.qname().cmp(rb.qname()))
        .then_with(|| ra.flag().cmp(&rb.flag()))
        .then_with(|| ra.mtid().cmp(&rb.mtid()))
        .then_with(|| ra.mpos().cmp(&rb.mpos()))
        .then_with(|| ra.tlen().cmp(&rb.tlen()))
}

/// Picard queryname sort comparator (htsjdk SAMRecordQueryNameComparator):
/// Lexicographic QNAME, then Read1 before Read2 (unpaired = 0, R1 = 1, R2 = 2),
/// then strand (forward before reverse), then primary before secondary,
/// then non-supplementary before supplementary, then mapped before unmapped, then coord.
#[inline]
pub fn cmp_queryname(a: &[u8], b: &[u8]) -> Ordering {
    let ra = BamRecRef::from_validated(a);
    let rb = BamRecRef::from_validated(b);
    ra.qname().cmp(rb.qname()).then_with(|| {
        let fa = ra.flag();
        let fb = rb.flag();
        let end_a = if (fa & BAM_FPAIRED) == 0 {
            0u8
        } else if (fa & BAM_FREAD1) != 0 {
            1u8
        } else if (fa & BAM_FREAD2) != 0 {
            2u8
        } else {
            0u8
        };
        let end_b = if (fb & BAM_FPAIRED) == 0 {
            0u8
        } else if (fb & BAM_FREAD1) != 0 {
            1u8
        } else if (fb & BAM_FREAD2) != 0 {
            2u8
        } else {
            0u8
        };
        end_a
            .cmp(&end_b)
            .then_with(|| ((fa & BAM_FREVERSE) != 0).cmp(&((fb & BAM_FREVERSE) != 0)))
            .then_with(|| ((fa & BAM_FSECONDARY) != 0).cmp(&((fb & BAM_FSECONDARY) != 0)))
            .then_with(|| ((fa & BAM_FSUPPLEMENTARY) != 0).cmp(&((fb & BAM_FSUPPLEMENTARY) != 0)))
            .then_with(|| ((fa & BAM_FUNMAP) != 0).cmp(&((fb & BAM_FUNMAP) != 0)))
            .then_with(|| ra.tid().cmp(&rb.tid()))
            .then_with(|| ra.pos().cmp(&rb.pos()))
    })
}

/// Picard duplicate sort key: (library_or_rg, unclipped_5p_tid, unclipped_5p, strand, mate_tid, mate_5p).
fn dup_sort_key<'a>(r: BamRecRef<'a>) -> (&'a [u8], i32, i32, u8, i32, i32, &'a [u8]) {
    let rg = r.get_aux_z(b"RG").unwrap_or(b"");
    let tid = if r.tid() < 0 { i32::MAX } else { r.tid() };
    let pos5 = if r.is_unmapped() {
        i32::MAX
    } else {
        r.unclipped_five_prime()
    };
    let rev = u8::from(r.is_reverse());
    let mtid = if r.mtid() < 0 { i32::MAX } else { r.mtid() };
    let mpos5 = if let Some(mc) = r.get_aux_z(b"MC") {
        if (r.flag() & 0x20) != 0 {
            unclipped_end_from_cigar_str(r.mpos() + 1, mc)
        } else {
            unclipped_start_from_cigar_str(r.mpos() + 1, mc)
        }
    } else {
        r.mpos() + 1
    };
    (rg, tid, pos5, rev, mtid, mpos5, r.qname())
}

#[inline]
pub fn cmp_duplicate(a: &[u8], b: &[u8]) -> Ordering {
    let ra = BamRecRef::from_validated(a);
    let rb = BamRecRef::from_validated(b);
    dup_sort_key(ra)
        .cmp(&dup_sort_key(rb))
        .then_with(|| ra.flag().cmp(&rb.flag()))
}

#[inline]
pub fn cmp_records(order: SortOrder, a: &[u8], b: &[u8]) -> Ordering {
    match order {
        SortOrder::Coordinate => cmp_coordinate(a, b),
        SortOrder::Queryname => cmp_queryname(a, b),
        SortOrder::Duplicate => cmp_duplicate(a, b),
        SortOrder::Unsorted => Ordering::Equal,
    }
}

static SPILL_COUNTER: AtomicU64 = AtomicU64::new(0);

/// External + in-memory parallel sorter that spills sorted runs to temp files when
/// `max_records_in_ram` is exceeded, then performs deterministic k-way merge.
pub struct RecordSorter {
    order: SortOrder,
    max_records: usize,
    threads: usize,
    tmp_dir: PathBuf,
    slab: Vec<u8>,
    spans: Vec<(usize, usize)>,
    spill_files: Vec<PathBuf>,
}

impl RecordSorter {
    pub fn new(
        order: SortOrder,
        max_records: usize,
        threads: usize,
        tmp_dir: Option<&Path>,
    ) -> io::Result<Self> {
        let base_tmp = match tmp_dir {
            Some(p) => p.to_path_buf(),
            None => std::env::temp_dir(),
        };
        Ok(Self {
            order,
            max_records: max_records.max(1000),
            threads: threads.max(1),
            tmp_dir: base_tmp,
            slab: Vec::with_capacity(4 * 1024 * 1024),
            spans: Vec::with_capacity(16384),
            spill_files: Vec::new(),
        })
    }

    #[inline]
    pub fn push(&mut self, raw: &[u8]) -> io::Result<()> {
        let s = self.slab.len();
        self.slab.extend_from_slice(raw);
        self.spans.push((s, self.slab.len()));
        if self.spans.len() >= self.max_records {
            self.spill()?;
        }
        Ok(())
    }

    fn sort_in_memory(&mut self) {
        let slab = &self.slab;
        let order = self.order;
        if self.threads > 1 && self.spans.len() >= 2048 {
            match order {
                SortOrder::Coordinate => {
                    // Schwartzian key extraction for ultra-fast parallel sort
                    let mut keyed: Vec<(i32, i32, usize, usize)> = self
                        .spans
                        .par_iter()
                        .map(|&(s, e)| {
                            let r = BamRecRef::from_validated(&slab[s..e]);
                            let t = if r.tid() < 0 { i32::MAX } else { r.tid() };
                            (t, r.pos(), s, e)
                        })
                        .collect();
                    keyed.par_sort_unstable_by(|a, b| {
                        a.0.cmp(&b.0)
                            .then_with(|| a.1.cmp(&b.1))
                            .then_with(|| cmp_coordinate(&slab[a.2..a.3], &slab[b.2..b.3]))
                    });
                    self.spans.clear();
                    self.spans.extend(keyed.into_iter().map(|(_, _, s, e)| (s, e)));
                }
                SortOrder::Queryname => {
                    self.spans
                        .par_sort_unstable_by(|&(s1, e1), &(s2, e2)| {
                            cmp_queryname(&slab[s1..e1], &slab[s2..e2])
                        });
                }
                SortOrder::Duplicate => {
                    self.spans
                        .par_sort_unstable_by(|&(s1, e1), &(s2, e2)| {
                            cmp_duplicate(&slab[s1..e1], &slab[s2..e2])
                        });
                }
                SortOrder::Unsorted => {}
            }
        } else {
            self.spans
                .sort_unstable_by(|&(s1, e1), &(s2, e2)| cmp_records(order, &slab[s1..e1], &slab[s2..e2]));
        }
    }

    fn spill(&mut self) -> io::Result<()> {
        if self.spans.is_empty() {
            return Ok(());
        }
        self.sort_in_memory();
        fs::create_dir_all(&self.tmp_dir)?;
        let id = SPILL_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
        let pid = std::process::id();
        let path = self.tmp_dir.join(format!("picard_fast_spill_{}_{}.bin", pid, id));
        let f = File::create(&path)?;
        let mut w = BufWriter::with_capacity(1024 * 1024, f);
        for &(s, e) in &self.spans {
            let rec = &self.slab[s..e];
            w.write_all(&(rec.len() as u32).to_le_bytes())?;
            w.write_all(rec)?;
        }
        w.flush()?;
        self.spill_files.push(path);
        self.slab.clear();
        self.spans.clear();
        Ok(())
    }

    /// Consume all sorted records in deterministic order and clean up any spill files.
    pub fn drain_sorted<F>(mut self, mut emit: F) -> io::Result<()>
    where
        F: FnMut(&[u8]) -> io::Result<()>,
    {
        if self.spill_files.is_empty() {
            self.sort_in_memory();
            for &(s, e) in &self.spans {
                emit(&self.slab[s..e])?;
            }
            return Ok(());
        }

        if !self.spans.is_empty() {
            self.spill()?;
        }

        let res = kway_merge_spill_files(&self.spill_files, self.order, emit);
        for p in &self.spill_files {
            let _ = fs::remove_file(p);
        }
        self.spill_files.clear();
        res
    }
}

impl Drop for RecordSorter {
    fn drop(&mut self) {
        for p in &self.spill_files {
            let _ = fs::remove_file(p);
        }
    }
}

struct HeapItem {
    order: SortOrder,
    src_idx: usize,
    rec: Vec<u8>,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for HeapItem {}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap via reverse ordering; tie-break by src_idx for determinism
        cmp_records(self.order, &other.rec, &self.rec)
            .then_with(|| other.src_idx.cmp(&self.src_idx))
    }
}

fn read_spill_record(r: &mut BufReader<File>, dst: &mut Vec<u8>) -> io::Result<bool> {
    let mut len_b = [0u8; 4];
    match r.read_exact(&mut len_b) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(false),
        Err(e) => return Err(e),
    }
    let len = u32::from_le_bytes(len_b) as usize;
    dst.resize(len, 0);
    r.read_exact(dst)?;
    Ok(true)
}

fn kway_merge_spill_files<F>(
    paths: &[PathBuf],
    order: SortOrder,
    mut emit: F,
) -> io::Result<()>
where
    F: FnMut(&[u8]) -> io::Result<()>,
{
    let mut readers: Vec<BufReader<File>> = Vec::with_capacity(paths.len());
    let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(paths.len());

    for (idx, p) in paths.iter().enumerate() {
        let mut r = BufReader::with_capacity(1024 * 1024, File::open(p)?);
        let mut buf = Vec::new();
        if read_spill_record(&mut r, &mut buf)? {
            heap.push(HeapItem {
                order,
                src_idx: idx,
                rec: buf,
            });
        }
        readers.push(r);
    }

    while let Some(mut item) = heap.pop() {
        emit(&item.rec)?;
        let idx = item.src_idx;
        if read_spill_record(&mut readers[idx], &mut item.rec)? {
            heap.push(item);
        }
    }
    Ok(())
}

/// Update header sort order tag cleanly.
pub fn update_header_sort_order(hdr: &mut BamHeader, order: SortOrder) {
    hdr.set_sort_order(order.as_str());
}
