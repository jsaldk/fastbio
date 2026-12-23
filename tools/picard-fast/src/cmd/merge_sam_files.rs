use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::io;

use crate::bam::BamHeader;
use crate::cli::PicardArgs;
use crate::io_util::{init_thread_pool, AlignmentInput, AlignmentOutput};
use crate::sort_util::{cmp_records, update_header_sort_order, RecordSorter, SortOrder};

pub fn run(raw_args: &[String]) -> io::Result<()> {
    let args = PicardArgs::parse(
        raw_args,
        &[("MSD", "MERGE_SEQUENCE_DICTIONARIES"), ("CO", "COMMENT")],
    )?;
    if args.help {
        println!(
            "USAGE: MergeSamFiles INPUT=<a.bam> INPUT=<b.bam> ... OUTPUT=<merged.bam> [SORT_ORDER=coordinate] [ASSUME_SORTED=false] [USE_THREADING=false] [CREATE_INDEX=true]"
        );
        return Ok(());
    }
    let global = args.global_opts()?;
    init_thread_pool(global.threads);

    let inputs = args.require_all("INPUT")?;
    let output_path = args.require_str("OUTPUT")?;
    let sort_order = SortOrder::parse(args.get_str("SORT_ORDER").unwrap_or("coordinate"))?;
    let assume_sorted = args.get_bool("ASSUME_SORTED", false)?;
    let merge_sq = args.get_bool("MERGE_SEQUENCE_DICTIONARIES", false)?;
    let comments = args.get_all("COMMENT");

    let per_reader_threads = if inputs.len() == 1 {
        global.threads
    } else {
        (global.threads / inputs.len()).max(1).min(4)
    };

    let mut readers: Vec<AlignmentInput> = Vec::with_capacity(inputs.len());
    for p in &inputs {
        readers.push(AlignmentInput::open(p, per_reader_threads)?);
    }

    let (mut merged_hdr, tid_maps) = merge_headers(&readers, merge_sq)?;
    update_header_sort_order(&mut merged_hdr, sort_order);
    for co in &comments {
        merged_hdr.add_comment(co);
    }

    let all_presorted = if sort_order == SortOrder::Unsorted {
        true
    } else if assume_sorted {
        true
    } else {
        readers.iter().all(|r| {
            r.header()
                .sort_order()
                .as_deref()
                .map(|s| s.eq_ignore_ascii_case(sort_order.as_str()))
                .unwrap_or(false)
        })
    };

    let create_index = global.create_index && sort_order == SortOrder::Coordinate;

    if sort_order == SortOrder::Unsorted {
        let mut out = AlignmentOutput::create(
            &output_path,
            &merged_hdr,
            global.compression_level,
            global.threads,
            false,
        )?;
        let mut buf = Vec::new();
        for (idx, r) in readers.iter_mut().enumerate() {
            let map = &tid_maps[idx];
            let needs_remap = map.is_some();
            r.for_each_record(|rec| {
                if needs_remap {
                    buf.clear();
                    buf.extend_from_slice(rec.raw);
                    remap_record_tids(&mut buf, map.as_ref().unwrap());
                    out.write_record(&buf)
                } else {
                    out.write_record(rec.raw)
                }
            })?;
        }
        return out.finish();
    }

    if all_presorted {
        let mut out = AlignmentOutput::create(
            &output_path,
            &merged_hdr,
            global.compression_level,
            global.threads,
            create_index,
        )?;
        let mut streams: Vec<BufferedStream> = readers
            .into_iter()
            .zip(tid_maps.into_iter())
            .map(|(r, m)| BufferedStream::new(r, m))
            .collect();

        let mut heap: BinaryHeap<MergeItem> = BinaryHeap::with_capacity(streams.len());
        for (i, st) in streams.iter_mut().enumerate() {
            if let Some(rec) = st.next_record()? {
                heap.push(MergeItem {
                    order: sort_order,
                    src_idx: i,
                    rec,
                });
            }
        }
        while let Some(item) = heap.pop() {
            out.write_record(&item.rec)?;
            let idx = item.src_idx;
            if let Some(next_rec) = streams[idx].next_record()? {
                heap.push(MergeItem {
                    order: sort_order,
                    src_idx: idx,
                    rec: next_rec,
                });
            }
        }
        return out.finish();
    }

    // Fallback: inputs not sorted -> sort via RecordSorter
    let mut sorter = RecordSorter::new(
        sort_order,
        global.max_records_in_ram,
        global.threads,
        global.tmp_dir.as_deref(),
    )?;
    let mut buf = Vec::new();
    for (idx, r) in readers.iter_mut().enumerate() {
        let map = &tid_maps[idx];
        r.for_each_record(|rec| {
            if let Some(m) = map {
                buf.clear();
                buf.extend_from_slice(rec.raw);
                remap_record_tids(&mut buf, m);
                sorter.push(&buf)
            } else {
                sorter.push(rec.raw)
            }
        })?;
    }
    let mut out = AlignmentOutput::create(
        &output_path,
        &merged_hdr,
        global.compression_level,
        global.threads,
        create_index,
    )?;
    sorter.drain_sorted(|rec| out.write_record(rec))?;
    out.finish()
}

fn merge_headers(
    readers: &[AlignmentInput],
    merge_sq: bool,
) -> io::Result<(BamHeader, Vec<Option<Vec<i32>>>)> {
    let first = readers[0].header();
    let mut refs = first.refs.clone();
    let mut ref_idx_map = first.ref_map.clone();
    let mut tid_maps: Vec<Option<Vec<i32>>> = Vec::with_capacity(readers.len());
    tid_maps.push(None);

    let mut sq_lines: Vec<Vec<u8>> = Vec::new();
    let mut rg_lines: Vec<Vec<u8>> = Vec::new();
    let mut pg_lines: Vec<Vec<u8>> = Vec::new();
    let mut co_lines: Vec<Vec<u8>> = Vec::new();
    let mut seen_sq: HashSet<String> = HashSet::new();
    let mut seen_rg: HashSet<Vec<u8>> = HashSet::new();
    let mut seen_pg: HashSet<Vec<u8>> = HashSet::new();
    let mut seen_co: HashSet<Vec<u8>> = HashSet::new();
    let mut hd_line: Option<Vec<u8>> = None;

    for (r_idx, reader) in readers.iter().enumerate() {
        let hdr = reader.header();
        if r_idx > 0 {
            let mut remap = Vec::with_capacity(hdr.refs.len());
            let mut identical = hdr.refs.len() == refs.len();
            for (i, (name, len)) in hdr.refs.iter().enumerate() {
                if let Some(&target_tid) = ref_idx_map.get(name) {
                    if refs[target_tid as usize].1 != *len {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("conflicting reference length for '{}'", name),
                        ));
                    }
                    if target_tid != i as i32 {
                        identical = false;
                    }
                    remap.push(target_tid);
                } else if merge_sq {
                    let new_tid = refs.len() as i32;
                    refs.push((name.clone(), *len));
                    ref_idx_map.insert(name.clone(), new_tid);
                    identical = false;
                    remap.push(new_tid);
                } else {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "sequence dictionary mismatch: '{}' missing (use MERGE_SEQUENCE_DICTIONARIES=true)",
                            name
                        ),
                    ));
                }
            }
            if identical {
                tid_maps.push(None);
            } else {
                tid_maps.push(Some(remap));
            }
        }

        for line in hdr.text.split(|&b| b == b'\n') {
            if line.is_empty() {
                continue;
            }
            if line.starts_with(b"@HD\t") {
                if hd_line.is_none() {
                    hd_line = Some(line.to_vec());
                }
            } else if line.starts_with(b"@SQ\t") {
                let mut sn = String::new();
                for f in line[4..].split(|&b| b == b'\t') {
                    if let Some(v) = f.strip_prefix(b"SN:") {
                        sn = String::from_utf8_lossy(v).into_owned();
                    }
                }
                if seen_sq.insert(sn) {
                    sq_lines.push(line.to_vec());
                }
            } else if line.starts_with(b"@RG\t") {
                if seen_rg.insert(line.to_vec()) {
                    rg_lines.push(line.to_vec());
                }
            } else if line.starts_with(b"@PG\t") {
                if seen_pg.insert(line.to_vec()) {
                    pg_lines.push(line.to_vec());
                }
            } else if line.starts_with(b"@CO\t") {
                if seen_co.insert(line.to_vec()) {
                    co_lines.push(line.to_vec());
                }
            }
        }
    }

    let mut text = Vec::new();
    if let Some(hd) = hd_line {
        text.extend_from_slice(&hd);
        text.push(b'\n');
    } else {
        text.extend_from_slice(b"@HD\tVN:1.6\tSO:coordinate\n");
    }
    for l in sq_lines.into_iter().chain(rg_lines).chain(pg_lines).chain(co_lines) {
        text.extend_from_slice(&l);
        text.push(b'\n');
    }
    Ok((BamHeader::new(text, refs), tid_maps))
}

#[inline]
fn remap_record_tids(raw: &mut [u8], map: &[i32]) {
    let tid = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    if tid >= 0 && (tid as usize) < map.len() {
        raw[0..4].copy_from_slice(&map[tid as usize].to_le_bytes());
    }
    let mtid = i32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]);
    if mtid >= 0 && (mtid as usize) < map.len() {
        raw[20..24].copy_from_slice(&map[mtid as usize].to_le_bytes());
    }
}

struct BufferedStream {
    input: AlignmentInput,
    tid_map: Option<Vec<i32>>,
    slab: Vec<u8>,
    spans: Vec<(usize, usize)>,
    idx: usize,
}

impl BufferedStream {
    fn new(input: AlignmentInput, tid_map: Option<Vec<i32>>) -> Self {
        Self {
            input,
            tid_map,
            slab: Vec::new(),
            spans: Vec::new(),
            idx: 0,
        }
    }

    fn next_record(&mut self) -> io::Result<Option<Vec<u8>>> {
        if self.idx >= self.spans.len() {
            self.idx = 0;
            if !self
                .input
                .next_record_batch(2 * 1024 * 1024, &mut self.slab, &mut self.spans)?
            {
                return Ok(None);
            }
        }
        let (s, e) = self.spans[self.idx];
        self.idx += 1;
        let mut v = self.slab[s..e].to_vec();
        if let Some(ref map) = self.tid_map {
            remap_record_tids(&mut v, map);
        }
        Ok(Some(v))
    }
}

struct MergeItem {
    order: SortOrder,
    src_idx: usize,
    rec: Vec<u8>,
}

impl PartialEq for MergeItem {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for MergeItem {}

impl PartialOrd for MergeItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MergeItem {
    fn cmp(&self, other: &Self) -> Ordering {
        cmp_records(self.order, &other.rec, &self.rec)
            .then_with(|| other.src_idx.cmp(&self.src_idx))
    }
}
