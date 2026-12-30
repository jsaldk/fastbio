use crate::cli::{parse_args, ArgKind, FlagSpec};
use crate::fastx::{for_each_record, for_each_record_in_chunk, open_mmap_chunks, write_record, ChunkData, FastxChunkReader, RawChunk, Record, DEFAULT_CHUNK_BYTES};
use crate::io::{open_input_with_threads, OutputWriter};

pub fn help_text() -> &'static str {
    "Sample FASTA/FASTQ records by proportion or count.\n\n\
Usage:\n  seqkit-fast sample [flags] [files...]\n\n\
Flags:\n\
  -p, --proportion float   sample probability per record (0.0..1.0)\n\
  -n, --number int         target number of records to sample\n\
  -s, --rand-seed int      random seed (default 11)\n\
  -2, --two-pass           two-pass mode for low-memory sampling (files only)\n\
  -h, --help               show help\n"
}

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: i64) -> Self {
        let mut s = (seed as u64).wrapping_add(0x9e3779b97f4a7c15);
        s = (s ^ (s >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        s = (s ^ (s >> 27)).wrapping_mul(0x94d049bb133111eb);
        Self {
            state: s ^ (s >> 31),
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() % (bound as u64)) as usize
    }
}

pub fn run(args: &[String]) -> Result<(), String> {
    let specs = vec![
        FlagSpec { short: Some('p'), long: "proportion", kind: ArgKind::Value },
        FlagSpec { short: Some('n'), long: "number", kind: ArgKind::Value },
        FlagSpec { short: Some('s'), long: "rand-seed", kind: ArgKind::Value },
        FlagSpec { short: Some('2'), long: "two-pass", kind: ArgKind::Bool },
    ];
    let parsed = parse_args(args, &specs)?;
    if parsed.help {
        print!("{}", help_text());
        return Ok(());
    }

    let prop = parsed.val("proportion").map(|s| s.parse::<f64>()).transpose().map_err(|_| "invalid -p/--proportion".to_string())?;
    let number = parsed.val("number").map(|s| s.parse::<usize>()).transpose().map_err(|_| "invalid -n/--number".to_string())?;
    let seed = parsed.val_i64("rand-seed", 11)?;
    let two_pass = parsed.flag("two-pass");
    let line_width = parsed.global.line_width;
    let files = parsed.input_files()?;

    if prop.is_none() && number.is_none() {
        return Err("sample requires -p/--proportion or -n/--number".into());
    }

    let mut rng = Rng::new(seed);
    let mut out = OutputWriter::create(&parsed.global.out_file, parsed.global.compress_level)?;
    let mut out_buf = Vec::with_capacity(256 * 1024);

    if let Some(p) = prop {
        if !(0.0..=1.0).contains(&p) {
            return Err(format!("proportion must be in [0, 1], got {}", p));
        }
        let mut scratch = Vec::new();
        for path in &files {
            if let Some((map, format, ranges)) = open_mmap_chunks(path, DEFAULT_CHUNK_BYTES)? {
                for (id, (st, en)) in ranges.into_iter().enumerate() {
                    let chunk = RawChunk {
                        id: id as u64,
                        format,
                        data: ChunkData::Mmap {
                            map: map.clone(),
                            start: st,
                            end: en,
                        },
                    };
                    for_each_record_in_chunk(&chunk, &mut scratch, |rec| {
                        if rng.next_f64() < p {
                            write_record(&mut out_buf, rec.name, rec.seq, rec.qual, line_width);
                            if out_buf.len() >= 256 * 1024 {
                                out.write_all(&out_buf)?;
                                out_buf.clear();
                            }
                        }
                        Ok(())
                    })?;
                }
                continue;
            }
            let reader = open_input_with_threads(path, parsed.global.threads)?;
            let mut cr = FastxChunkReader::new(reader);
            let mut raw_buf = Vec::with_capacity(1024 * 1024);
            while let Some(chunk) = cr.next_chunk_reuse(raw_buf)? {
                for_each_record_in_chunk(&chunk, &mut scratch, |rec| {
                    if rng.next_f64() < p {
                        write_record(&mut out_buf, rec.name, rec.seq, rec.qual, line_width);
                        if out_buf.len() >= 256 * 1024 {
                            out.write_all(&out_buf)?;
                            out_buf.clear();
                        }
                    }
                    Ok(())
                })?;
                raw_buf = chunk.data.into_owned_vec().unwrap_or_else(|| Vec::with_capacity(1024 * 1024));
            }
        }
        if !out_buf.is_empty() {
            out.write_all(&out_buf)?;
        }
        out.finish()?;
        return Ok(());
    }

    let k = number.unwrap();
    if k == 0 {
        out.finish()?;
        return Ok(());
    }

    if two_pass {
        if files.iter().any(|f| f == "-") {
            return Err("two-pass mode (-2) cannot be used with stdin".into());
        }
        let mut total = 0usize;
        for path in &files {
            let reader = open_input_with_threads(path, parsed.global.threads)?;
            for_each_record(reader, |_| {
                total += 1;
                Ok(())
            })?;
        }
        let mut chosen: Vec<usize> = Vec::with_capacity(k.min(total));
        for i in 0..total {
            if i < k {
                chosen.push(i);
            } else {
                let j = rng.next_usize(i + 1);
                if j < k {
                    chosen[j] = i;
                }
            }
        }
        chosen.sort_unstable();
        let mut pos = 0usize;
        let mut next_pick = 0usize;
        for path in &files {
            if next_pick >= chosen.len() {
                break;
            }
            let reader = open_input_with_threads(path, parsed.global.threads)?;
            for_each_record(reader, |rec| {
                if next_pick < chosen.len() && pos == chosen[next_pick] {
                    write_record(&mut out_buf, rec.name, rec.seq, rec.qual, line_width);
                    next_pick += 1;
                    if out_buf.len() >= 256 * 1024 {
                        out.write_all(&out_buf)?;
                        out_buf.clear();
                    }
                }
                pos += 1;
                Ok(())
            })?;
        }
    } else {
        // Single-pass reservoir sampling preserving original relative order
        let mut reservoir: Vec<(usize, Record)> = Vec::with_capacity(k);
        let mut seen = 0usize;
        for path in &files {
            let reader = open_input_with_threads(path, parsed.global.threads)?;
            for_each_record(reader, |rec| {
                if seen < k {
                    reservoir.push((
                        seen,
                        Record {
                            name: rec.name.to_vec(),
                            seq: rec.seq.to_vec(),
                            qual: rec.qual.map(|q| q.to_vec()),
                        },
                    ));
                } else {
                    let j = rng.next_usize(seen + 1);
                    if j < k {
                        reservoir[j] = (
                            seen,
                            Record {
                                name: rec.name.to_vec(),
                                seq: rec.seq.to_vec(),
                                qual: rec.qual.map(|q| q.to_vec()),
                            },
                        );
                    }
                }
                seen += 1;
                Ok(())
            })?;
        }
        reservoir.sort_by_key(|item| item.0);
        for (_, rec) in reservoir {
            write_record(
                &mut out_buf,
                &rec.name,
                &rec.seq,
                rec.qual.as_deref(),
                line_width,
            );
            if out_buf.len() >= 256 * 1024 {
                out.write_all(&out_buf)?;
                out_buf.clear();
            }
        }
    }

    if !out_buf.is_empty() {
        out.write_all(&out_buf)?;
    }
    out.finish()?;
    Ok(())
}
