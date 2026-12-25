use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::bam::{
    BamRecRef, BAM_FPAIRED, BAM_FQCFAIL, BAM_FREAD1, BAM_FREAD2, BAM_FSECONDARY,
    BAM_FSUPPLEMENTARY,
};
use crate::bgzf::BgzfWriter;
use crate::cli::PicardArgs;
use crate::io_util::{init_thread_pool, AlignmentInput};
use crate::simd;

enum FastqSink {
    Plain(BufWriter<File>),
    Gzip(Box<BgzfWriter<File>>),
}

impl FastqSink {
    fn create<P: AsRef<Path>>(path: P, level: u32, threads: usize) -> io::Result<Self> {
        let p = path.as_ref();
        let is_gz = p
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("gz") || e.eq_ignore_ascii_case("bgz"))
            .unwrap_or(false);
        let f = File::create(p)?;
        if is_gz {
            Ok(FastqSink::Gzip(Box::new(BgzfWriter::new(f, level, threads))))
        } else {
            Ok(FastqSink::Plain(BufWriter::with_capacity(4 * 1024 * 1024, f)))
        }
    }

    #[inline]
    fn write_all(&mut self, data: &[u8]) -> io::Result<()> {
        match self {
            FastqSink::Plain(w) => w.write_all(data),
            FastqSink::Gzip(w) => w.write_all_bytes(data),
        }
    }

    fn finish(self) -> io::Result<()> {
        match self {
            FastqSink::Plain(mut w) => w.flush(),
            FastqSink::Gzip(w) => {
                let _ = w.finish()?;
                Ok(())
            }
        }
    }
}

struct PendingMate {
    is_read1: bool,
    formatted: Vec<u8>,
}

#[derive(Clone, Copy)]
enum DecodedKind {
    Single,
    Unpaired,
    Read1,
    Read2,
}

struct DecodedEntry {
    kind: DecodedKind,
    qname_span: (usize, usize),
    fq_span: (usize, usize),
}

pub fn run(raw_args: &[String]) -> io::Result<()> {
    let args = PicardArgs::parse(
        raw_args,
        &[
            ("F", "FASTQ"),
            ("F2", "SECOND_END_FASTQ"),
            ("FU", "UNPAIRED_FASTQ"),
            ("INTER", "INTERLEAVE"),
            ("RC", "RE_REVERSE"),
            ("NON_PF", "INCLUDE_NON_PF_READS"),
            ("R1_TRIM", "READ1_TRIM"),
            ("R2_TRIM", "READ2_TRIM"),
            ("R1_MAX_BASES", "READ1_MAX_BASES_TO_WRITE"),
            ("R2_MAX_BASES", "READ2_MAX_BASES_TO_WRITE"),
        ],
    )?;
    if args.help {
        println!(
            "USAGE: SamToFastq INPUT=<in.bam> FASTQ=<r1.fq[.gz]> [SECOND_END_FASTQ=<r2.fq[.gz]>] [UNPAIRED_FASTQ=<un.fq[.gz]>] [INTERLEAVE=false] [RE_REVERSE=true]"
        );
        return Ok(());
    }
    let global = args.global_opts()?;
    init_thread_pool(global.threads);

    let input_path = args.require_str("INPUT")?;
    let fq1_path = args.require_str("FASTQ")?;
    let fq2_path = args.get_str("SECOND_END_FASTQ").map(|s| s.to_string());
    let fqu_path = args.get_str("UNPAIRED_FASTQ").map(|s| s.to_string());
    let interleave = args.get_bool("INTERLEAVE", false)?;
    let re_reverse = args.get_bool("RE_REVERSE", true)?;
    let include_non_pf = args.get_bool("INCLUDE_NON_PF_READS", false)?;
    let include_non_primary = args.get_bool("INCLUDE_NON_PRIMARY_ALIGNMENTS", false)?;
    let r1_trim = args.get_usize("READ1_TRIM", 0)?;
    let r2_trim = args.get_usize("READ2_TRIM", 0)?;
    let r1_max = args
        .get_str("READ1_MAX_BASES_TO_WRITE")
        .filter(|s| !s.eq_ignore_ascii_case("null"))
        .map(|s| s.parse::<usize>())
        .transpose()
        .map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid READ1_MAX_BASES_TO_WRITE",
            )
        })?;
    let r2_max = args
        .get_str("READ2_MAX_BASES_TO_WRITE")
        .filter(|s| !s.eq_ignore_ascii_case("null"))
        .map(|s| s.parse::<usize>())
        .transpose()
        .map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid READ2_MAX_BASES_TO_WRITE",
            )
        })?;

    let paired_mode = fq2_path.is_some() || interleave;
    let sink_threads = if paired_mode && fq2_path.is_some() {
        (global.threads / 2).max(1)
    } else {
        global.threads
    };

    let mut input = AlignmentInput::open(&input_path, global.threads)?;
    let mut sink1 = FastqSink::create(&fq1_path, global.compression_level, sink_threads)?;
    let mut sink2 = match fq2_path {
        Some(ref p) => Some(FastqSink::create(p, global.compression_level, sink_threads)?),
        None => None,
    };
    let mut sinku = match fqu_path {
        Some(ref p) => Some(FastqSink::create(p, global.compression_level, 1)?),
        None => None,
    };

    let mut pending: FxHashMap<Vec<u8>, PendingMate> = FxHashMap::default();
    let mut free_keys: Vec<Vec<u8>> = Vec::with_capacity(4096);
    let mut free_bufs: Vec<Vec<u8>> = Vec::with_capacity(4096);
    let mut batch_r1: Vec<u8> = Vec::with_capacity(2 * 1024 * 1024);
    let mut batch_r2: Vec<u8> = Vec::with_capacity(2 * 1024 * 1024);
    let mut batch_u: Vec<u8> = Vec::new();
    let has_fu = sinku.is_some();

    let decode_chunk = |slab: &[u8], chunk: &[(usize, usize)]| -> (Vec<u8>, Vec<DecodedEntry>) {
        let mut out_buf = Vec::with_capacity(chunk.len() * 260);
        let mut entries = Vec::with_capacity(chunk.len());
        let mut seq_buf = Vec::with_capacity(256);
        let mut qual_buf = Vec::with_capacity(256);
        for &(s, e) in chunk {
            let rec = BamRecRef::from_validated(&slab[s..e]);
            let flag = rec.flag();
            if !include_non_primary && (flag & (BAM_FSECONDARY | BAM_FSUPPLEMENTARY)) != 0 {
                continue;
            }
            if !include_non_pf && (flag & BAM_FQCFAIL) != 0 {
                continue;
            }
            let is_paired = (flag & BAM_FPAIRED) != 0;
            let is_r1 = (flag & BAM_FREAD1) != 0;
            let is_r2 = (flag & BAM_FREAD2) != 0;

            let (kind, suffix, trim, max_b) = if !paired_mode {
                (DecodedKind::Single, None, r1_trim, r1_max)
            } else if !is_paired {
                if !has_fu {
                    continue;
                }
                (DecodedKind::Unpaired, None, r1_trim, r1_max)
            } else if is_r1 {
                (DecodedKind::Read1, Some(b"/1".as_slice()), r1_trim, r1_max)
            } else if is_r2 {
                (DecodedKind::Read2, Some(b"/2".as_slice()), r2_trim, r2_max)
            } else {
                continue;
            };

            decode_read_seq_qual(rec, re_reverse, &mut seq_buf, &mut qual_buf);
            let (sq, qu) = slice_read(&seq_buf, &qual_buf, trim, max_b);
            let qn = rec.qname();
            let qn_start = out_buf.len() + 1; // right after '@'
            let fq_start = out_buf.len();
            append_fastq_record(qn, suffix, sq, qu, &mut out_buf);
            entries.push(DecodedEntry {
                kind,
                qname_span: (qn_start, qn_start + qn.len()),
                fq_span: (fq_start, out_buf.len()),
            });
        }
        (out_buf, entries)
    };

    input.for_each_batch(|slab, spans| {
        batch_r1.clear();
        batch_r2.clear();
        batch_u.clear();
        if global.threads > 1 && spans.len() >= 1024 {
            let chunk_sz = (spans.len() / (global.threads * 2)).max(512);
            let parts: Vec<(Vec<u8>, Vec<DecodedEntry>)> = spans
                .par_chunks(chunk_sz)
                .map(|ch| decode_chunk(slab, ch))
                .collect();
            for (buf, entries) in parts {
                emit_entries(
                    &buf,
                    &entries,
                    interleave,
                    &mut pending,
                    &mut free_keys,
                    &mut free_bufs,
                    &mut batch_r1,
                    &mut batch_r2,
                    &mut batch_u,
                    has_fu,
                );
            }
        } else {
            let (buf, entries) = decode_chunk(slab, spans);
            emit_entries(
                &buf,
                &entries,
                interleave,
                &mut pending,
                &mut free_keys,
                &mut free_bufs,
                &mut batch_r1,
                &mut batch_r2,
                &mut batch_u,
                has_fu,
            );
        }
        if !batch_r1.is_empty() {
            sink1.write_all(&batch_r1)?;
        }
        if !batch_r2.is_empty() {
            if let Some(ref mut s2) = sink2 {
                s2.write_all(&batch_r2)?;
            }
        }
        if !batch_u.is_empty() {
            if let Some(ref mut su) = sinku {
                su.write_all(&batch_u)?;
            }
        }
        Ok(())
    })?;

    sink1.finish()?;
    if let Some(s2) = sink2 {
        s2.finish()?;
    }
    if let Some(su) = sinku {
        su.finish()?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_entries(
    buf: &[u8],
    entries: &[DecodedEntry],
    interleave: bool,
    pending: &mut FxHashMap<Vec<u8>, PendingMate>,
    free_keys: &mut Vec<Vec<u8>>,
    free_bufs: &mut Vec<Vec<u8>>,
    batch_r1: &mut Vec<u8>,
    batch_r2: &mut Vec<u8>,
    batch_u: &mut Vec<u8>,
    has_fu: bool,
) {
    for ent in entries {
        let fq = &buf[ent.fq_span.0..ent.fq_span.1];
        match ent.kind {
            DecodedKind::Single => {
                batch_r1.extend_from_slice(fq);
            }
            DecodedKind::Unpaired => {
                if has_fu {
                    batch_u.extend_from_slice(fq);
                }
            }
            DecodedKind::Read1 | DecodedKind::Read2 => {
                let is_r1 = matches!(ent.kind, DecodedKind::Read1);
                let qn = &buf[ent.qname_span.0..ent.qname_span.1];
                if let Some((old_key, mut mate)) = pending.remove_entry(qn) {
                    if mate.is_read1 == is_r1 {
                        mate.formatted.clear();
                        mate.formatted.extend_from_slice(fq);
                        pending.insert(old_key, mate);
                        continue;
                    }
                    if is_r1 {
                        batch_r1.extend_from_slice(fq);
                        if interleave {
                            batch_r1.extend_from_slice(&mate.formatted);
                        } else {
                            batch_r2.extend_from_slice(&mate.formatted);
                        }
                    } else {
                        batch_r1.extend_from_slice(&mate.formatted);
                        if interleave {
                            batch_r1.extend_from_slice(fq);
                        } else {
                            batch_r2.extend_from_slice(fq);
                        }
                    }
                    if free_keys.len() < 65536 {
                        free_keys.push(old_key);
                    }
                    if free_bufs.len() < 65536 {
                        free_bufs.push(mate.formatted);
                    }
                } else {
                    let mut key = free_keys.pop().unwrap_or_else(|| Vec::with_capacity(qn.len()));
                    key.clear();
                    key.extend_from_slice(qn);
                    let mut fbuf = free_bufs.pop().unwrap_or_else(|| Vec::with_capacity(fq.len()));
                    fbuf.clear();
                    fbuf.extend_from_slice(fq);
                    pending.insert(
                        key,
                        PendingMate {
                            is_read1: is_r1,
                            formatted: fbuf,
                        },
                    );
                }
            }
        }
    }
}

#[inline]
fn decode_read_seq_qual(
    rec: BamRecRef<'_>,
    re_reverse: bool,
    seq_buf: &mut Vec<u8>,
    qual_buf: &mut Vec<u8>,
) {
    let l_seq = rec.l_seq();
    seq_buf.resize(l_seq, 0);
    qual_buf.resize(l_seq, 0);
    if l_seq == 0 {
        return;
    }
    let do_rc = re_reverse && rec.is_reverse();
    if do_rc {
        simd::decode_seq_revcomp(rec.seq_packed(), l_seq, seq_buf);
    } else {
        simd::decode_seq(rec.seq_packed(), l_seq, seq_buf);
    }
    let qual = rec.qual();
    if qual[0] == 0xFF {
        qual_buf.fill(b'!');
    } else if do_rc {
        simd::qual_to_ascii_rev(qual, qual_buf);
    } else {
        simd::qual_to_ascii(qual, qual_buf);
    }
}

#[inline]
fn slice_read<'a>(
    seq: &'a [u8],
    qual: &'a [u8],
    trim: usize,
    max_bases: Option<usize>,
) -> (&'a [u8], &'a [u8]) {
    let start = trim.min(seq.len());
    let rem = &seq[start..];
    let qrem = &qual[start..];
    let len = match max_bases {
        Some(m) => m.min(rem.len()),
        None => rem.len(),
    };
    (&rem[..len], &qrem[..len])
}

#[inline]
fn append_fastq_record(
    qname: &[u8],
    suffix: Option<&[u8]>,
    seq: &[u8],
    qual: &[u8],
    out: &mut Vec<u8>,
) {
    out.push(b'@');
    out.extend_from_slice(qname);
    if let Some(suf) = suffix {
        if !qname.ends_with(suf) {
            out.extend_from_slice(suf);
        }
    }
    out.push(b'\n');
    out.extend_from_slice(seq);
    out.extend_from_slice(b"\n+\n");
    out.extend_from_slice(qual);
    out.push(b'\n');
}
